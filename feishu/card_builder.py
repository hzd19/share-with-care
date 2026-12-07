"""Feishu Card JSON 2.0 builders for Share with Care V2 bot."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from core.schemas import (
    ActionDecision,
    CheckResponse,
    CheckStatus,
    RiskItem,
    RiskSeverity,
    SendStatus,
)

DATA_BOUNDARY_NOTE = "本机 Ollama 推理 · 原文经飞书通道但不上传第三方云端大模型"

_GROUP_LABELS: dict[str, str] = {
    "staff": "工作人员群 (staff)",
    "public": "公开群 (public)",
}

_ACTION_LABELS: dict[ActionDecision, str] = {
    ActionDecision.KEEP: "保留",
    ActionDecision.MASK: "打码",
    ActionDecision.GENERALIZE: "泛化",
    ActionDecision.OMIT: "省略",
}


def _base_card(
    title: str,
    template: str,
    elements: list[dict[str, Any]],
) -> dict[str, Any]:
    elements_with_footer = [
        *elements,
        {"tag": "hr"},
        {
            "tag": "div",
            "text": {
                "tag": "plain_text",
                "content": DATA_BOUNDARY_NOTE,
            },
        },
    ]
    return {
        "schema": "2.0",
        "config": {
            "update_multi": True,
            "enable_forward": False,
        },
        "header": {
            "title": {
                "tag": "plain_text",
                "content": title,
            },
            "template": template,
        },
        "body": {
            "elements": elements_with_footer,
        },
    }


def _plain_div(content: str) -> dict[str, Any]:
    return {
        "tag": "div",
        "text": {
            "tag": "plain_text",
            "content": content,
        },
    }


def _risk_elements(risks: Sequence[RiskItem]) -> list[dict[str, Any]]:
    elements: list[dict[str, Any]] = []
    for idx, risk in enumerate(risks, start=1):
        color = "red" if risk.severity is RiskSeverity.HIGH else "orange"
        severity_label = {
            RiskSeverity.HIGH: "高风险",
            RiskSeverity.MEDIUM: "中风险",
            RiskSeverity.LOW: "低风险",
        }[risk.severity]
        action_label = _ACTION_LABELS.get(risk.recommended_action, risk.recommended_action.value)
        elements.append(
            {
                "tag": "markdown",
                "content": f"<font color='{color}'>[{severity_label} · 建议{action_label}] 风险 {idx}</font>",
            }
        )
        elements.append(
            _plain_div(f"原文片段：{risk.span_text}\n理由：{risk.reason}")
        )
    return elements


def build_checking_card() -> dict[str, Any]:
    """Build the initial placeholder card shown while Ollama is running."""
    return _base_card(
        title="隐私检查中",
        template="blue",
        elements=[
            _plain_div("正在本机 Ollama 分析隐私风险，请稍候…"),
        ],
    )


def build_clarification_card(questions: Sequence[str]) -> dict[str, Any]:
    """Build the follow-up clarification card when sharing context is incomplete."""
    question_lines = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))
    elements: list[dict[str, Any]] = [
        _plain_div("为了准确判断哪些信息可以保留，请补充以下分享情境："),
        _plain_div(question_lines or "请补充分享目的与目标受众。"),
        _plain_div(
            "请直接回复补充，例如：\n"
            "目的：同步任务交接\n"
            "受众：公开群（或 工作人员群）\n"
            "授权：未授权（或 已授权）\n"
            "回复「取消」可结束本次检查。"
        ),
    ]
    return _base_card(
        title="需要补充分享情境",
        template="orange",
        elements=elements,
    )


def build_review_failed_card(response: CheckResponse) -> dict[str, Any]:
    """Build the card shown when dual-pass review fails (no send form)."""
    elements: list[dict[str, Any]] = [
        _plain_div("二次复查未通过，修改稿中仍存在未处理的隐私风险，已禁止直接发送。请调整原文或情境后重新发起检查。"),
    ]
    if response.review and response.review.residual_risks:
        elements.append(_plain_div("残留风险明细："))
        elements.extend(_risk_elements(response.review.residual_risks))
    if (response.revised_text or "").strip():
        elements.append(_plain_div("当前修改稿（仅供参考，不可发送）："))
        elements.append(_plain_div(response.revised_text or ""))
    return _base_card(
        title="二次复查未通过 · 已拦截",
        template="red",
        elements=elements,
    )


def build_error_card(error_message: str) -> dict[str, Any]:
    """Build the fail-closed error card (no send form)."""
    return _base_card(
        title="隐私检查异常 · 已安全停止",
        template="red",
        elements=[
            _plain_div(error_message or "本地隐私检查失败，请检查 Ollama 服务后重试。"),
        ],
    )


def build_sending_card(target_group_alias: str) -> dict[str, Any]:
    """Build the transient card returned immediately after user confirms send."""
    group_label = _GROUP_LABELS.get(target_group_alias, target_group_alias)
    return _base_card(
        title="正在发送确认稿",
        template="blue",
        elements=[
            _plain_div(f"正在将确认稿发送至「{group_label}」，请稍候…"),
        ],
    )


def build_receipt_card(
    status: SendStatus | Literal["CANCELLED"],
    message: str,
    target_group_alias: str | None = None,
    platform_message_id: str | None = None,
) -> dict[str, Any]:
    """Build the final receipt card without any send form."""
    if status == "CANCELLED":
        title, template = "已取消发送", "grey"
    elif status is SendStatus.SENT:
        title, template = "发送回执 · SENT", "green"
    elif status is SendStatus.REJECTED:
        title, template = "发送回执 · REJECTED", "orange"
    elif status is SendStatus.UNKNOWN:
        title, template = "发送回执 · UNKNOWN（需人工核对）", "orange"
    else:
        title, template = "发送回执 · FAILED", "red"

    elements: list[dict[str, Any]] = []
    if target_group_alias:
        group_label = _GROUP_LABELS.get(target_group_alias, target_group_alias)
        elements.append(_plain_div(f"目标群：{group_label}"))
    elements.append(_plain_div(message))
    if platform_message_id:
        elements.append(_plain_div(f"飞书消息 ID：{platform_message_id}"))
    return _base_card(title=title, template=template, elements=elements)


def build_result_card(
    response: CheckResponse,
    allowed_group_aliases: Sequence[str],
    default_group_alias: str | None = None,
) -> dict[str, Any]:
    """Build the privacy check result card (and confirmation form when eligible)."""
    if response.status is CheckStatus.NEEDS_CLARIFICATION:
        return build_clarification_card(response.clarification_questions)
    if response.status is CheckStatus.BLOCKED_ERROR:
        return build_error_card(
            response.error_message or "本地隐私检查失败，请检查 Ollama 服务后重试。"
        )
    if response.review is not None and not response.review.passed:
        return build_review_failed_card(response)

    if response.status is CheckStatus.PASS_READY:
        title, template = "隐私检查通过 · 可确认发送", "green"
        status_text = "检查状态：未发现明显隐私风险（PASS_READY）"
    else:
        title, template = "隐私检查完成 · 建议修改后发送", "orange"
        status_text = "检查状态：已生成建议修改稿（REVISION_SUGGESTED）"

    elements: list[dict[str, Any]] = [_plain_div(status_text)]

    if response.risks:
        elements.append(_plain_div(f"识别到 {len(response.risks)} 项风险与处理建议："))
        elements.extend(_risk_elements(response.risks))
    else:
        elements.append(_plain_div("未识别出需要脱敏的隐私风险项。"))

    revised_text = (response.revised_text or "").strip()
    elements.append(_plain_div("建议修改稿："))
    elements.append(_plain_div(revised_text or "（无建议修改稿）"))

    if response.kept_summary:
        elements.append(_plain_div("保留的必要信息：" + "、".join(response.kept_summary)))
    if response.omitted_summary:
        elements.append(_plain_div("省略或脱敏信息：" + "、".join(response.omitted_summary)))
    if response.review and response.review.info_loss_warnings:
        elements.append(
            _plain_div("信息完整性提示：" + "；".join(response.review.info_loss_warnings))
        )

    can_confirm = bool(response.review and response.review.passed and revised_text)
    configured_aliases = [
        alias for alias in ("staff", "public") if alias in allowed_group_aliases
    ]

    if can_confirm and configured_aliases:
        select_element: dict[str, Any] = {
            "tag": "select_static",
            "name": "target_group_alias",
            "required": True,
            "placeholder": {
                "tag": "plain_text",
                "content": "请选择目标群",
            },
            "options": [
                {
                    "text": {"tag": "plain_text", "content": _GROUP_LABELS[alias]},
                    "value": alias,
                }
                for alias in configured_aliases
            ],
        }
        if default_group_alias in configured_aliases:
            select_element["initial_option"] = default_group_alias

        elements.append(
            {
                "tag": "form",
                "name": "confirm_send_form",
                "elements": [
                    select_element,
                    {
                        "tag": "button",
                        "name": "confirm_send_btn",
                        "text": {"tag": "plain_text", "content": "确认并发送"},
                        "type": "primary",
                        "form_action_type": "submit",
                        "behaviors": [
                            {
                                "type": "callback",
                                "value": {
                                    "action": "confirm_send",
                                    "draft_id": response.draft_id,
                                },
                            }
                        ],
                    },
                ],
            }
        )
        elements.append(
            {
                "tag": "button",
                "name": "cancel_btn",
                "text": {"tag": "plain_text", "content": "取消"},
                "type": "default",
                "behaviors": [
                    {
                        "type": "callback",
                        "value": {
                            "action": "cancel",
                            "draft_id": response.draft_id,
                        },
                    }
                ],
            }
        )
    elif can_confirm:
        elements.append(_plain_div("当前未配置可发送的目标群（staff / public），无法发送。"))
    else:
        elements.append(_plain_div("该草稿未满足复查与非空修改稿条件，不可直接发送。"))

    return _base_card(title=title, template=template, elements=elements)
