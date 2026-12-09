"""Deterministic detection of Chinese campus identifiers."""

import re

from core.schemas import ActionDecision, RiskCategory, RiskItem, RiskSeverity


_RULES = (
    (
        re.compile(r"(?<![0-9])1[3-9][0-9](?:[0-9]{8}|\*{4}[0-9]{4})(?![0-9])"),
        RiskCategory.DIRECT_IDENTIFIER,
        RiskSeverity.HIGH,
        ActionDecision.OMIT,
        "手机号可用于识别或联系个人。",
    ),
    (
        re.compile(r"(?<![0-9])[0-9]{17}[0-9Xx](?![0-9Xx])"),
        RiskCategory.DIRECT_IDENTIFIER,
        RiskSeverity.HIGH,
        ActionDecision.OMIT,
        "身份证号码可直接识别个人。",
    ),
    (
        re.compile(
            r"学号[:：]?\s*(?![A-Za-z0-9_*#-]*[xX*#]{3,})"
            r"(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{6,}"
        ),
        RiskCategory.DIRECT_IDENTIFIER,
        RiskSeverity.MEDIUM,
        ActionDecision.OMIT,
        "学号可用于关联学生身份。",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_%+.-])[A-Za-z0-9_%+.-]+"
            r"@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
        ),
        RiskCategory.DIRECT_IDENTIFIER,
        RiskSeverity.MEDIUM,
        ActionDecision.MASK,
        "邮箱可用于识别或联系个人。",
    ),
    (
        re.compile(
            r"(?:宿舍[:：]?[^\S\r\n]*)?(?:紫荆(?:园)?|南区)?[0-9]+号楼[0-9]+室"
            r"|宿舍[:：][^\S\r\n]*[^\s，。；、！？：,.!?;:]+"
            r"|宿舍[^\S\r\n]*[A-Za-z0-9#\-]+[号楼栋室房]*"
        ),
        RiskCategory.QUASI_IDENTIFIER,
        RiskSeverity.MEDIUM,
        ActionDecision.GENERALIZE,
        "具体宿舍或房间可用于定位学生住处。",
    ),
    (
        re.compile(
            r"\bwx(?:id)?_[A-Za-z0-9_-]{4,}\b"
            r"|(?:微信号|微信|WeChat)\s*(?:[是为]\s*)?"
            r"(?:[:：]\s*|(?=[A-Za-z0-9_-]*[0-9_-]))[A-Za-z][A-Za-z0-9_-]{4,}",
            re.I,
        ),
        RiskCategory.DIRECT_IDENTIFIER,
        RiskSeverity.HIGH,
        ActionDecision.OMIT,
        "私人微信号属于个人联系方式，未经授权不应外传。",
    ),
    (
        re.compile(
            r"(?:银行卡(?:号)?|卡号|建行|工行|农行|中行|招行|尾号)[^\S\r\n]*(?:尾号)?[:：]?\s*[0-9]{4,}"
        ),
        RiskCategory.SENSITIVE_ATTRIBUTE,
        RiskSeverity.HIGH,
        ActionDecision.OMIT,
        "银行卡或账户尾号属于敏感财务信息，不应在群通知中公开。",
    ),
)


def scan_text(text: str) -> list[RiskItem]:
    """Return matches in text order with half-open character offsets."""
    risks = [
        RiskItem(
            span_text=match.group(),
            start_idx=match.start(),
            end_idx=match.end(),
            category=category,
            severity=severity,
            recommended_action=action,
            reason=reason,
            source="rule",
        )
        for pattern, category, severity, action, reason in _RULES
        for match in pattern.finditer(text)
    ]
    return sorted(risks, key=lambda risk: risk.start_idx or 0)


def scan_residual_risks(
    revised_text: str, allowed_spans: set[str] | None = None
) -> list[RiskItem]:
    allowed = allowed_spans if allowed_spans is not None else set()
    return [
        risk.model_copy(update={"source": "review"})
        for risk in scan_text(revised_text)
        if risk.severity in (RiskSeverity.HIGH, RiskSeverity.MEDIUM)
        and risk.span_text not in allowed
    ]
