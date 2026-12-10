"""Local Gradio workspace for checking and forwarding campus messages."""

from __future__ import annotations

from bisect import insort
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from difflib import SequenceMatcher
from html import escape
from operator import itemgetter
import os
from pathlib import Path
import re
import sys
from threading import Lock
from time import perf_counter

import gradio as gr

# Support both direct script execution and importing the app package.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.audit_logger import AuditLogger
from core.confirmation import ConfirmationError, ConfirmationManager
from core.llm_client import OllamaPrivacyClient, load_ollama_config_from_env
from core.privacy_engine import PrivacyEngine
from core.schemas import (
    ActionDecision,
    AudienceScope,
    AuditLogEntry,
    AuthorizationStatus,
    ChannelType,
    CheckRequest,
    CheckResponse,
    CheckStatus,
    ConfirmRequest,
    ConfirmToken,
    RiskItem,
    RiskSeverity,
    SendRequest,
    SendStatus,
    ShareContext,
    utc_now,
)
from feishu.webhook_sender import FeishuWebhookSender, load_feishu_groups_from_env


_AUDIENCES = {
    AudienceScope.STAFF_INTERNAL: "工作人员",
    AudienceScope.COURSE_TEAM: "课程或项目组",
    AudienceScope.PUBLIC_GROUP: "跨组公开群",
    AudienceScope.CUSTOM: "其他受众",
}
_AUTHORIZATIONS = {
    AuthorizationStatus.UNKNOWN: "待确认",
    AuthorizationStatus.AUTHORIZED: "已获授权",
    AuthorizationStatus.UNAUTHORIZED: "未获授权",
    AuthorizationStatus.NOT_APPLICABLE: "不涉及他人隐私",
}
_MANUAL_COPY = ChannelType.MANUAL_COPY.value
_CHANNELS = {
    "staff": "工作人员测试群 (staff)",
    "public": "模拟公开大群 (public)",
    _MANUAL_COPY: "手动复制（微信 / QQ）",
}
_COPIED_RECEIPT = "已复制到剪贴板，请手动粘贴至微信 / QQ 发送。"
_COPY_TO_CLIPBOARD = """
async (text) => {
    if (!text) return [];
    const receipt = document.querySelector("#swc-receipt [role='status']");
    try {
        await navigator.clipboard.writeText(text);
    } catch {
        if (receipt?.textContent.includes("已复制到剪贴板")) {
            receipt.textContent = "剪贴板写入失败，请从最终发送稿手动复制。";
        }
    }
    return [];
}
"""
_PLACEHOLDER = '<p class="swc-placeholder">提交左侧原文后，在此展示修改依据</p>'
_ANNOTATED_LABEL = "待分享原文（已标出风险）"
_LOADING = """
<div class="swc-skeleton" aria-busy="true">
    <div class="swc-skeleton-bar" aria-hidden="true"></div>
    <div class="swc-skeleton-lines" aria-hidden="true"><span></span><span></span><span></span></div>
    <p>正在本机模型分析风险并生成建议稿…</p>
</div>
"""
_DEFAULT_RECEIPT = '<p class="swc-receipt">确认后可使用所选渠道</p>'
_LOCKED_RECEIPT = '<p class="swc-receipt swc-ok" role="status">最终稿已锁定，可以交付</p>'
_CONFIRMATION_CHANGED = "内容或目标渠道已变更，请重新确认"
_RECEIPTS = {
    SendStatus.SENT: "已发送至飞书，请在目标群核对。",
    SendStatus.REJECTED: "交付未执行，请核对最终稿和目标渠道后重新确认。",
    SendStatus.UNKNOWN: "发送结果未明，请先在飞书目标群人工核查，勿直接重发。",
    SendStatus.FAILED: "发送失败，请核对目标群后重新确认。",
}
_WEBHOOK_URL = re.compile(r"""https?://[^\s<>"']*(?:webhook|/bot/v2/hook/)[^\s<>"']*""", re.I)
# FeishuWebhookSender forwards these fixed ConfirmationManager rejections.
_DUPLICATE_REJECTIONS = ("No active confirmation token.", "The confirmation token was revoked.")


@dataclass(frozen=True)
class _Input:
    raw_text: str = ""
    purpose: str = ""
    audience_scope: str = AudienceScope.STAFF_INTERNAL.value
    authorization: str = AuthorizationStatus.UNKNOWN.value
    target_group_alias: str | None = _MANUAL_COPY


def _delivery_label(alias: str | None) -> str:
    return "复制确认稿" if alias == _MANUAL_COPY else "发送至飞书测试群"


def _severity_class(risk: RiskItem) -> str:
    return " swc-sev-high" if risk.severity is RiskSeverity.HIGH else ""


def _risk_badge(index: int, risk: RiskItem) -> str:
    return f'<sup class="swc-badge{_severity_class(risk)}">{index}</sup>'


def _render_revised_diff(
    raw_display: str, revised_display: str, numbered: list[tuple[int, int, int, RiskItem]]
) -> str:
    parts = []
    has_marks = False
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, raw_display, revised_display, autojunk=False).get_opcodes():
        text = escape(revised_display[j1:j2])
        badges = ""
        if tag in ("replace", "delete"):
            badges = "".join(_risk_badge(index, risk) for index, start, end, risk in numbered
                             if start < i2 and end > i1)
        if badges:
            has_marks = True
            text = (f'<mark class="swc-diff-replace">{text}{badges}</mark>' if tag == "replace"
                    else f'<span class="swc-diff-omitted">已省略{badges}</span>')
        parts.append(text)
    return "".join(parts) if has_marks else ""


def _locate_risks(
    raw_text: str, risks: list[RiskItem]
) -> tuple[list[tuple[int, int, RiskItem]], list[RiskItem]]:
    positioned = []
    search = []
    for risk in risks:
        start, end = risk.start_idx, risk.end_idx
        if start is not None and end is not None and 0 <= start < end <= len(raw_text) and (
            raw_text[start:end] == risk.span_text
        ):
            positioned.append((start, end, risk))
        else:
            search.append(risk)

    # Explicit offsets take precedence over guesses for repeated text.
    matched = []
    unmatched = []
    for start, end, risk in sorted(positioned, key=itemgetter(0)):
        if matched and start < matched[-1][1]:
            unmatched.append(risk)
        else:
            matched.append((start, end, risk))

    for risk in search:
        span = risk.span_text
        if not span:
            unmatched.append(risk)
            continue
        start = raw_text.find(span)
        for used_start, used_end, _ in matched:
            if start == -1 or start + len(span) <= used_start:
                break
            if start < used_end:
                start = raw_text.find(span, used_end)
        if start == -1:
            unmatched.append(risk)
        else:
            insort(matched, (start, start + len(span), risk), key=itemgetter(0))

    return matched, unmatched


_EXAMPLES = {
    "活动集合登记": _Input(
        "各位志愿者同学好，本周六09:00在图书馆东门广场集合，09:20准时入场布置，"
        "请大家提前吃好早饭并佩戴工作证。签到表和物资由小禾统一带过去，他昨晚刚搬到"
        "紫荆7号楼412室，早上会顺路去南区快递点取宣传单，如果临时找不到人可以直接打他"
        "手机 13800001234。另外，报销表里还需要核对一下他本人的学号 2023010098 和"
        "建行尾号 6618 的补贴账户，麻烦财务组同学顺手核一下，辛苦大家！",
        "通知工作人员集合时间、地点和签到安排",
        AudienceScope.STAFF_INTERNAL,
        AuthorizationStatus.UNKNOWN,
        "staff",
    ),
    "跨组任务交接": _Input(
        "同步一下本周宣传物料的进度：原定由视觉组林同学负责的海报终稿校对，因为她近期在"
        "北医六院复诊调药、状态不太稳定，已经向指导老师请了这周的病假，暂时无法继续跟进。"
        "经组内协调，这部分校对工作改由乙组接手，麻烦大家在周五16:00前完成全部文字和"
        "二维码核对，定稿直接上传到飞书「课程共享文件夹/终稿区」。如果对原稿图层有疑问，"
        "可以先在群里讨论，不用私下联系她（微信号 lin_private99），感谢各位跨组配合！",
        "通知跨组成员接手校对任务及提交时间",
        AudienceScope.PUBLIC_GROUP,
        AuthorizationStatus.UNAUTHORIZED,
        "public",
    ),
}


@dataclass
class _State:
    # Gradio keeps this object server-side, separately for each browser session.
    revision: int = 0
    draft_id: str | None = None
    raw_text: str = ""
    annotated_html: str = ""
    final_annotated_html: str = ""
    final_text: str = ""
    result_html: str = _PLACEHOLDER
    check_status: tuple[str, str] = ("待检查", "neutral")
    delivery_html: str = ""
    user_acknowledged: bool = False
    confirm_token: ConfirmToken | None = None
    pending_check: _Input | None = None
    sending: bool = False
    delivery_status: SendStatus | None = None
    audit_check: AuditLogEntry | None = None
    token_used_or_revoked: bool = False

    @property
    def checking(self) -> bool:
        return self.pending_check is not None

    @property
    def can_confirm(self) -> bool:
        return (
            self.draft_id is not None
            and not self.sending
            and self.delivery_status not in (SendStatus.SENT, SendStatus.UNKNOWN)
        )

    @property
    def can_send(self) -> bool:
        return (
            self.can_confirm
            and self.confirm_token is not None
            and self.confirm_token.expires_at > utc_now()
        )


class WebUIController:
    """Coordinate local checks, explicit confirmation, and one-shot delivery."""

    def __init__(
        self,
        engine: PrivacyEngine,
        confirmation_manager: ConfirmationManager,
        sender: FeishuWebhookSender,
        group_aliases: Iterable[str] = ("staff", "public"),
        *,
        private_values: Iterable[str] = (),
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.engine = engine
        self.confirmation_manager = confirmation_manager
        self.sender = sender
        self.audit_logger = audit_logger
        feishu_aliases = tuple(alias for alias in group_aliases if alias in _CHANNELS and alias != _MANUAL_COPY)
        self.group_aliases = (*feishu_aliases, _MANUAL_COPY)
        self._private_values = tuple(sorted(filter(None, private_values), key=len, reverse=True))
        self._lock = Lock()

    def _log_audit(self, entry: AuditLogEntry) -> None:
        if self.audit_logger is not None:
            try:
                self.audit_logger.log(entry)
            except Exception:
                # An audit failure must not change the check or delivery result.
                pass

    def _log_send(
        self, check: AuditLogEntry | None, status: SendStatus, duplicate: bool, started: float,
        channel: ChannelType,
    ) -> None:
        if self.audit_logger is None:
            return
        self._log_audit(AuditLogEntry(
            channel=channel,
            target_group_alias=_MANUAL_COPY if channel is ChannelType.MANUAL_COPY else None,
            audience_scope=check.audience_scope if check else AudienceScope.CUSTOM,
            check_status=check.check_status if check else CheckStatus.NEEDS_CLARIFICATION,
            risk_count=check.risk_count if check else 0,
            send_status=status,
            elapsed_ms=int((perf_counter() - started) * 1000),
            is_duplicate_blocked=duplicate,
            metadata={"event": "duplicate_blocked" if duplicate else "send"},
        ))

    def _safe_text(self, value: str, *, preserve_offsets: bool = False) -> str:
        def redact(text: str) -> str:
            return "█" * len(text) if preserve_offsets else "［已隐藏］"

        value = _WEBHOOK_URL.sub(lambda match: redact(match[0]), value)
        for secret in self._private_values:
            value = value.replace(secret, redact(secret))
        return value

    def _escape(self, value: str) -> str:
        return escape(self._safe_text(value))

    def _risk_details(
        self, raw_text: str, risks: list[RiskItem], revised_text: str | None,
    ) -> tuple[str, str, str]:
        matched, unmatched = _locate_risks(raw_text, risks)
        numbered = [(index, *span) for index, span in enumerate(matched, 1)]
        # Redact the whole source before slicing so highlights cannot split a credential.
        display_text = self._safe_text(raw_text, preserve_offsets=True)
        source = []
        reasons = []
        cursor = 0
        for index, start, end, risk in numbered:
            source.append(escape(display_text[cursor:start]))
            source.append(
                f'<mark class="swc-mark{_severity_class(risk)}">'
                f"{escape(display_text[start:end])}{_risk_badge(index, risk)}</mark>"
            )
            reasons.append(f"<li>{_risk_badge(index, risk)} {self._escape(risk.reason)}</li>")
            cursor = end
        source.append(escape(display_text[cursor:]))
        for index, risk in enumerate(unmatched, len(matched) + 1):
            span = f"{self._escape(risk.span_text)} · " if risk.span_text not in raw_text else ""
            reasons.append(f"<li>{_risk_badge(index, risk)} {span}{self._escape(risk.reason)}</li>")

        diff = ""
        if numbered and revised_text is not None and revised_text != raw_text:
            diff = _render_revised_diff(
                display_text, self._safe_text(revised_text, preserve_offsets=True), numbered,
            )
        return (
            "".join(source),
            f'<ol class="swc-reasons">{"".join(reasons)}</ol>',
            diff,
        )

    def _result(
        self, raw_text: str, response: CheckResponse, passed: bool
    ) -> tuple[tuple[str, str], str, str, str]:
        def items(values: Iterable[str]) -> str:
            return "".join(f"<li>{self._escape(value)}</li>" for value in values)

        status = response.status
        annotated_html = ""
        diff = ""
        if status is CheckStatus.NEEDS_CLARIFICATION:
            title, tone = "需补充信息", "warn"
            details = f"<ul>{items(response.clarification_questions)}</ul>"
        elif status is CheckStatus.BLOCKED_ERROR:
            title, tone = "检查异常", "error"
            details = "<p>请重新开始隐私检查。</p>"
        else:
            title, tone = ("可直接分享", "ok") if status is CheckStatus.PASS_READY else ("建议修改", "warn")
            if not passed:
                title, tone = "复查未通过", "error"
            review = response.review
            risks = response.risks + (review.residual_risks if review and not passed else [])
            risks = [risk for risk in risks if risk.recommended_action is not ActionDecision.KEEP]
            if risks:
                annotated_html, details, diff = self._risk_details(
                    raw_text, risks, response.revised_text if passed else None,
                )
            elif passed:
                details = "<p>未发现需要修改的隐私风险。</p>"
            else:
                details = "<p>请修改原文后重新检查。</p>"
            if review and review.info_loss_warnings:
                details += f'<ul class="swc-review">{items(review.info_loss_warnings)}</ul>'
            if response.kept_summary:
                kept = " · ".join(self._escape(item) for item in response.kept_summary)
                details += f'<p class="swc-kept"><span class="swc-kept-tag">保留</span> {kept}</p>'
        return (title, tone), f'<div class="swc-result">{details}</div>', annotated_html, diff

    def new_state(self) -> _State:
        return _State()

    def _invalidate(self, state: _State) -> None:
        if state.draft_id is not None:
            self.confirmation_manager.invalidate_draft(state.draft_id)
        if state.confirm_token is not None and state.confirm_token.expires_at > utc_now():
            state.token_used_or_revoked = True
        state.confirm_token = None
        state.user_acknowledged = False

    def invalidate(self, state: _State) -> None:
        with self._lock:
            self._invalidate_input(state)

    def edit_original(self, state: _State) -> None:
        with self._lock:
            self._invalidate_input(state)
            state.annotated_html = ""

    def edit_final(self, state: _State) -> None:
        with self._lock:
            state.final_annotated_html = ""

    def _invalidate_input(self, state: _State) -> None:
        if state.checking:
            self._reset(state)
        else:
            self._invalidate(state)
            if state.delivery_status in (SendStatus.REJECTED, SendStatus.FAILED):
                state.delivery_status = None
                state.delivery_html = ""

    def invalidate_if_changed(
        self,
        state: _State,
        final_text: str,
        target_group_alias: str | None,
        *,
        invalidate_unlocked: bool = False,
    ) -> bool:
        with self._lock:
            token = state.confirm_token
            if token is None:
                if invalidate_unlocked:
                    self._invalidate_input(state)
                return invalidate_unlocked
            if final_text == state.final_text and target_group_alias == token.target_group_alias:
                return False
            self._invalidate(state)
            state.delivery_html = (
                f'<p class="swc-receipt swc-warn" role="status">{escape(_CONFIRMATION_CHANGED)}</p>'
            )
            return True

    def _reset(self, state: _State) -> None:
        self._invalidate(state)
        state.revision += 1
        state.draft_id = None
        state.raw_text = ""
        state.annotated_html = ""
        state.final_annotated_html = ""
        state.final_text = ""
        state.result_html = _PLACEHOLDER
        state.check_status = ("待检查", "neutral")
        state.delivery_html = ""
        state.delivery_status = None
        state.audit_check = None
        state.pending_check = None
        state.sending = False

    def clear(self, state: _State) -> _Input:
        with self._lock:
            self._reset(state)
        return _Input(target_group_alias=self.group_aliases[0])

    def load_example(self, state: _State, name: str) -> _Input:
        self.clear(state)
        example = _EXAMPLES.get(name, _Input())
        if example.target_group_alias not in self.group_aliases:
            return _Input(example.raw_text, example.purpose, example.audience_scope, example.authorization)
        return example

    def start_check(
        self,
        state: _State,
        raw_text: str,
        purpose: str,
        audience_scope: str,
        authorization: str,
        target_group_alias: str | None,
    ) -> int:
        with self._lock:
            self._reset(state)
            state.raw_text = raw_text
            state.pending_check = _Input(
                raw_text, purpose, audience_scope, authorization,
                target_group_alias if target_group_alias in self.group_aliases else None,
            )
            state.check_status = ("检查中…", "loading")
            state.result_html = _LOADING
            state.delivery_html = '<p class="swc-receipt" role="status">正在本机分析隐私风险，请稍候…</p>'
            return state.revision

    def finish_check(self, state: _State, expected_revision: int | None) -> bool:
        with self._lock:
            snapshot = state.pending_check
            if state.revision != expected_revision or snapshot is None:
                return False
            raw_text = state.raw_text

        started = perf_counter()
        try:
            if raw_text.strip():
                response = self.engine.check(
                    CheckRequest(
                        raw_text=raw_text,
                        context=ShareContext(
                            purpose=snapshot.purpose,
                            audience_scope=snapshot.audience_scope,
                            authorization=snapshot.authorization,
                            target_group_alias=snapshot.target_group_alias,
                        ),
                    )
                )
            else:
                response = CheckResponse(
                    status=CheckStatus.NEEDS_CLARIFICATION,
                    clarification_questions=["请输入待分享原文。"],
                )
            has_review = (
                response.status in (CheckStatus.PASS_READY, CheckStatus.REVISION_SUGGESTED)
                and response.review is not None
            )
            final_text = self._safe_text(response.revised_text or "") if has_review else ""
            passed = has_review and response.review.passed and bool(final_text.strip())
            status, result_html, annotated_html, diff = self._result(raw_text, response, passed)
        except Exception:
            response = CheckResponse(status=CheckStatus.BLOCKED_ERROR)
            final_text = ""
            passed = False
            status, result_html, annotated_html, diff = self._result(raw_text, response, passed)

        audit_entry = None
        with self._lock:
            applied = state.revision == expected_revision and state.checking
            if applied:
                try:
                    if passed:
                        self.confirmation_manager.register_draft(response, checked_scope=snapshot.audience_scope)
                        state.draft_id = response.draft_id
                    state.final_text = final_text
                except Exception:
                    response = CheckResponse(status=CheckStatus.BLOCKED_ERROR)
                    status, result_html, annotated_html, diff = self._result(raw_text, response, False)
                state.check_status = status
                state.result_html = result_html
                state.annotated_html = annotated_html
                state.final_annotated_html = diff
                state.pending_check = None
                state.token_used_or_revoked = False
                if state.can_confirm:
                    state.delivery_html = '<p class="swc-receipt">请核对最终稿与目标渠道</p>'
                elif state.final_text:
                    state.delivery_html = '<p class="swc-receipt">请编辑待复查稿，再点击左箭头重新检查。</p>'
                else:
                    state.delivery_html = ""
            if self.audit_logger is not None:
                audit_entry = AuditLogEntry(
                    audience_scope=(
                        snapshot.audience_scope if snapshot.audience_scope in _AUDIENCES else AudienceScope.CUSTOM
                    ),
                    check_status=response.status,
                    risk_count=len(response.risks),
                    elapsed_ms=int((perf_counter() - started) * 1000),
                    metadata={"event": "check", "review_passed": response.review and response.review.passed},
                )
                if applied:
                    state.audit_check = audit_entry
        if audit_entry is not None:
            self._log_audit(audit_entry)
        return applied

    def check(
        self,
        state: _State,
        raw_text: str,
        purpose: str,
        audience_scope: str,
        authorization: str,
        target_group_alias: str | None,
    ) -> None:
        revision = self.start_check(
            state, raw_text, purpose, audience_scope, authorization, target_group_alias
        )
        self.finish_check(state, revision)

    def _receipt(self, state: _State, status: SendStatus, message: str | None = None) -> None:
        tone = "ok" if status is SendStatus.SENT else "warn"
        state.delivery_status = status
        state.delivery_html = (
            f'<p class="swc-receipt swc-{tone}" role="status">'
            f'<strong>{escape(status.name)}</strong> · {self._escape(message or _RECEIPTS[status])}</p>'
        )

    def confirm(
        self, state: _State, final_text: str, target_group_alias: str | None, user_acknowledged: bool
    ) -> None:
        with self._lock:
            if not state.can_confirm:
                return
            self._invalidate(state)
            try:
                if not user_acknowledged:
                    raise ConfirmationError()
                if (
                    target_group_alias not in self.group_aliases
                    or self._safe_text(final_text) != final_text
                ):
                    raise ConfirmationError()
                state.confirm_token = self.confirmation_manager.confirm(
                    ConfirmRequest(
                        draft_id=state.draft_id,
                        final_text=final_text,
                        target_group_alias=target_group_alias,
                        user_acknowledged=user_acknowledged,
                    )
                )
            except ValueError as error:
                message = str(error) if isinstance(error, ConfirmationError) else ""
                self._receipt(state, SendStatus.REJECTED, message or "请核对最终稿和目标渠道，并勾选确认。")
                return
            state.final_text = final_text
            state.token_used_or_revoked = False
            state.user_acknowledged = True
            state.delivery_status = None
            state.delivery_html = ""

    def send_updates(
        self, state: _State, final_text: str, target_group_alias: str | None
    ) -> Iterator[str]:
        started = perf_counter()
        manual_copy = target_group_alias == _MANUAL_COPY
        channel = ChannelType.MANUAL_COPY if manual_copy else ChannelType.WEB_WEBHOOK
        with self._lock:
            audit_check = state.audit_check
            duplicate = state.token_used_or_revoked
            token = state.confirm_token if state.can_send else None
            if token is not None:
                confirmed_text = state.final_text
                state.confirm_token = None
                state.user_acknowledged = False
                state.sending = True
                state.token_used_or_revoked = True
                draft_id = token.draft_id
                revision = state.revision
            elif state.confirm_token is not None:
                self._invalidate(state)
                self._receipt(state, SendStatus.REJECTED)
        if token is None:
            self._log_send(audit_check, SendStatus.REJECTED, duplicate, started, channel)
            yield ""
            return

        status = SendStatus.REJECTED
        duplicate = False
        copy_payload = ""
        try:
            # Disable the primary action before delivery begins.
            yield ""
            if final_text == confirmed_text and target_group_alias == token.target_group_alias:
                request = SendRequest(
                    token_id=token.token_id, final_text=final_text,
                    target_group_alias=target_group_alias, channel=channel,
                )
                if manual_copy:
                    try:
                        self.confirmation_manager.consume_for_send(request)
                    except ConfirmationError as error:
                        duplicate = str(error) in _DUPLICATE_REJECTIONS
                    else:
                        status = SendStatus.SENT
                else:
                    status = SendStatus.UNKNOWN
                    try:
                        result = self.sender.send(request, self.confirmation_manager)
                        status = SendStatus(result.status)
                        duplicate = status is SendStatus.REJECTED and result.message in _DUPLICATE_REJECTIONS
                    except Exception:
                        # An unexpected transport error may occur after Feishu accepted the message.
                        pass
        finally:
            with self._lock:
                self.confirmation_manager.invalidate_draft(draft_id)
                if revision == state.revision:
                    state.sending = False
                    if manual_copy and status is SendStatus.SENT:
                        copy_payload = final_text
                    self._receipt(state, status, _COPIED_RECEIPT if copy_payload else None)
            self._log_send(audit_check, status, duplicate, started, channel)
        yield copy_payload

    def send(self, state: _State, final_text: str, target_group_alias: str | None) -> None:
        for _ in self.send_updates(state, final_text, target_group_alias):
            pass


def create_default_controller() -> WebUIController:
    ollama = load_ollama_config_from_env()
    groups = load_feishu_groups_from_env()
    private_values = [ollama.base_url, ollama.model]
    for group in groups.values():
        private_values.extend((group.webhook_url.get_secret_value(), group.secret.get_secret_value()))
    return WebUIController(
        PrivacyEngine(OllamaPrivacyClient(ollama)),
        ConfirmationManager((*groups, _MANUAL_COPY)),
        FeishuWebhookSender(groups),
        groups,
        private_values=private_values,
        audit_logger=AuditLogger(),
    )


_CSS = """
.gradio-container {
    --swc-bg: #f3f6fb;
    --swc-surface: #ffffff;
    --swc-control: #f6f9fd;
    --swc-control-border: #cfdbe9;
    --swc-ink: #142238;
    --swc-muted: #4b5d75;
    --swc-teal: #2563eb;
    --swc-border: #d8e1ee;
    --swc-focus: 0 0 0 3px rgba(37, 99, 235, .14);
    --body-background-fill: var(--swc-bg);
    --body-text-color: var(--swc-ink);
    --block-label-text-color: var(--swc-muted);
    --input-background-fill: var(--swc-control);
    --input-border-color: var(--swc-control-border);
    --background-fill-primary: var(--swc-surface);
    --color-accent: var(--swc-teal);
    --color-accent-soft: #e5eefb;
    --checkbox-background-color-selected: var(--swc-teal);
    --checkbox-border-color-selected: var(--swc-teal);
    --checkbox-border-color-focus: var(--swc-teal);
    --input-border-color-focus: var(--swc-teal);
    --font: "PingFang SC", "Microsoft YaHei", -apple-system, sans-serif;
    background: radial-gradient(64rem 38rem at 82% -8%, rgba(37, 99, 235, 0.058), transparent 64%),
                radial-gradient(46rem 32rem at 14% 104%, rgba(56, 189, 248, 0.04), transparent 62%),
                var(--swc-bg) !important;
    color: var(--swc-ink);
    font-family: var(--font);
    padding: 0 !important;
}
.gradio-container footer { display: none !important; }
.gradio-container > .main:has(#swc-shell) { padding: 0; }
#swc-shell {
    width: 100%; max-width: 1240px; margin: 0 auto; padding: 14px 20px;
    box-sizing: border-box; gap: 0;
}
#swc-topbar, #swc-workspace .swc-actions { flex-wrap: nowrap; align-items: center; }
#swc-topbar { justify-content: space-between; height: 44px; margin-bottom: 14px; }
#swc-brand { flex: 1 1 auto !important; min-width: 0 !important; }
#swc-brand .html-container, #swc-workspace .html-container { width: 100%; padding: 0; }
.swc-brand { height: 40px; display: flex; gap: 10px; align-items: center; white-space: nowrap; }
.swc-brand h1 {
    margin: 0; font-size: 18px; font-weight: 700; color: var(--swc-ink);
    overflow: hidden; text-overflow: ellipsis;
}
.swc-brand span { overflow: hidden; text-overflow: ellipsis; font-size: 12px; color: var(--swc-muted); }
#swc-examples {
    flex: 0 0 auto !important; width: auto !important; align-items: center; gap: 8px; flex-wrap: nowrap;
}
#swc-example {
    flex: 0 0 165px !important; width: 165px !important; min-width: 165px !important;
    border: 0; background: transparent; box-shadow: none; overflow: visible;
}
#swc-examples > button { flex: 0 0 auto !important; width: auto !important; padding: 0 14px; }

#swc-workspace {
    gap: 10px; flex-wrap: nowrap; align-items: stretch;
    --layout-gap: 14px;
    --form-gap-width: 0px;
}
#swc-workspace > .swc-card {
    position: relative; z-index: 1;
    height: clamp(640px, calc(100dvh - 86px), 880px); box-sizing: border-box; padding: 20px; gap: 14px;
    display: flex; flex-direction: column; min-width: 0 !important;
    border-radius: 16px;
    background: linear-gradient(180deg, #ffffff 0%, #fcfdff 100%);
    border: 1px solid rgba(208, 220, 236, 0.94);
    box-shadow: 0 1px 2px rgba(20, 34, 56, 0.04), 0 12px 30px rgba(20, 34, 56, 0.06),
                inset 0 1px 0 rgba(255, 255, 255, 0.96);
}
#swc-workspace .form, #swc-workspace .block, #swc-workspace .wrap-inner {
    border: 0 !important; background: transparent !important;
    box-shadow: none !important; padding: 0 !important;
}
#swc-workspace .form { overflow: visible; gap: 0; }
#swc-workspace .swc-primary-slot {
    flex: 1 1 0; min-height: 200px;
    display: grid; grid-template: minmax(0, 1fr) / minmax(0, 1fr); gap: 0;
}
#swc-workspace .swc-primary-slot > * { grid-area: 1 / 1; min-height: 0; }
#swc-workspace .form:has(:is(#swc-raw, #swc-final)):not(.hidden),
#swc-workspace :is(#swc-raw, #swc-final):not(.hidden),
#swc-workspace :is(#swc-raw, #swc-final) > label,
#swc-workspace :is(#swc-raw, #swc-final) .input-container,
#swc-workspace :is(#swc-raw-annotated, #swc-final-annotated) .html-container,
#swc-workspace :is(#swc-raw-annotated, #swc-final-annotated) .html-container > div {
    flex: 1 1 0; display: flex; flex-direction: column;
    min-height: 0 !important; height: auto !important;
}
#swc-workspace .swc-field-label {
    display: block; margin: 0; padding: 0; height: 18px; flex: 0 0 18px;
    font-size: 12.5px; font-weight: 600; line-height: 18px; color: var(--swc-muted);
}
#swc-workspace :is(#swc-raw, #swc-final, .swc-metadata .block) { overflow: visible; }
#swc-workspace .swc-header-slot { height: 28px; flex: 0 0 28px; align-items: center; flex-wrap: nowrap; }
#swc-workspace .swc-final-header { gap: 6px; }
#swc-workspace .swc-status-slot { flex: 0 0 auto; width: max-content; }
#swc-workspace .swc-final-header h2 { overflow: hidden; text-overflow: ellipsis; }
:is(#swc-edit-raw, #swc-edit-final) {
    flex: 0 0 auto; height: 26px; min-height: 0; padding: 0 10px;
    border: 1px solid var(--swc-border); border-radius: 999px;
    color: var(--swc-muted);
    font-size: 12.5px; white-space: nowrap;
}
#swc-transfer-slot {
    position: relative; z-index: 30;
    flex: 0 0 36px !important; width: 36px !important;
    display: flex; flex-direction: row; justify-content: center; align-items: flex-start;
    padding-top: 152px; overflow: visible !important;
}
#swc-recheck-final {
    width: 34px; min-width: 34px; height: 34px; min-height: 34px; padding: 0;
    border-radius: 50%; border: 1px solid var(--swc-control-border);
    background: linear-gradient(180deg, #ffffff 0%, #f3f7fc 100%);
    box-shadow: 0 4px 12px rgba(20, 34, 56, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.96);
    color: var(--swc-teal); font-size: 16px; line-height: 1; position: relative; overflow: visible;
}
#swc-recheck-final:enabled:is(:hover, :focus-visible) {
    border-color: var(--swc-teal); color: #1d4ed8;
    box-shadow: var(--swc-focus), 0 4px 12px rgba(37, 99, 235, 0.12),
                inset 0 1px 0 rgba(255, 255, 255, 0.96);
}
#swc-recheck-final:disabled {
    opacity: 1; cursor: not-allowed; background: var(--swc-control);
    border-color: var(--swc-border); color: #8a9ab0; box-shadow: none;
}
#swc-recheck-final::after {
    content: "将最终稿覆盖至左侧原文并重新检查";
    position: absolute; bottom: calc(100% + 8px); left: 50%; transform: translateX(-50%);
    background: var(--swc-ink); color: #ffffff; font-size: 12px; padding: 5px 10px;
    border-radius: 6px; white-space: nowrap; pointer-events: none; opacity: 0; z-index: 40;
    box-shadow: 0 4px 12px rgba(20, 34, 56, .16);
}
#swc-recheck-final:disabled::after { content: "生成最终稿后可覆盖至左侧重检"; }
#swc-recheck-final:is(:hover, :focus-visible)::after { opacity: 1; }
.swc-header {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    height: 28px;
}
.swc-header h2 {
    margin: 0; font-size: 16px; font-weight: 700; color: var(--swc-ink); white-space: nowrap;
}
.swc-pill {
    display: inline-flex; gap: 6px; align-items: center; white-space: nowrap;
    border-radius: 999px; padding: 2px 9px; font-size: 12.5px; font-weight: 600;
    color: var(--swc-muted); background: #edf2f9;
}
.swc-pill.swc-ok { background: #e5f4ed; color: #0f513f; }
.swc-pill.swc-warn { background: #fdf3e7; color: #7a4b15; }
.swc-pill.swc-error { background: #fff0ee; color: #84382e; }
.swc-pill.swc-loading::before {
    content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--swc-teal);
    animation: swc-pulse 1.6s ease-in-out infinite;
}

#swc-workspace .swc-context { flex: 0 0 auto; height: 216px; gap: 14px; }
#swc-workspace .swc-metadata { gap: 12px; }
#swc-workspace .swc-metadata > * { flex: 0 0 64px; height: 64px; }
#swc-workspace .swc-rationale { flex: 0 0 auto; gap: 6px; }
#swc-workspace .swc-fields { flex-wrap: nowrap; gap: 12px; }
#swc-workspace .swc-fields .form { gap: 12px; }
#swc-workspace [data-testid="block-info"] {
    display: block; box-sizing: border-box; height: 18px; flex: 0 0 18px;
    margin: 0 0 6px; padding: 0; border: 0;
    font-size: 12.5px; font-weight: 600; line-height: 18px; color: var(--swc-muted);
}
#swc-workspace :is(textarea, .swc-purpose input, .swc-metadata .wrap:has(> .wrap-inner), .swc-annotated-surface),
#swc-example .wrap:has(> .wrap-inner) {
    box-sizing: border-box; border: 1px solid var(--swc-control-border);
    background: var(--swc-control); border-radius: 10px;
    box-shadow: inset 0 1px 2px rgba(20, 34, 56, 0.03);
    color: var(--swc-ink);
}
#swc-workspace :is(textarea:focus, .swc-purpose input:focus, .swc-metadata .wrap:has(> .wrap-inner):focus-within),
#swc-example .wrap:has(> .wrap-inner):focus-within {
    background: var(--swc-surface); border-color: var(--swc-teal); box-shadow: var(--swc-focus); outline: 0;
}
#swc-workspace textarea { resize: none; overflow-y: auto; }
#swc-workspace :is(#swc-raw, #swc-final) textarea,
#swc-workspace .swc-annotated-surface {
    flex: 1 1 0; height: 100% !important; min-height: 0 !important; max-height: none !important;
    padding: 10px 12px; font-size: 14px; line-height: 1.6;
}
#swc-workspace :is(#swc-raw-annotated, #swc-final-annotated) { overflow: hidden; }
#swc-workspace :is(#swc-raw-annotated, #swc-final-annotated) .html-container { height: 100% !important; }
#swc-workspace :is(#swc-raw-annotated, #swc-final-annotated) .html-container > div { gap: 6px; }
.swc-annotated-surface { overflow: hidden auto; overflow-wrap: anywhere; white-space: pre-wrap; }
#swc-workspace :is(.swc-purpose textarea, .swc-purpose input, .swc-metadata .wrap:has(> .wrap-inner)),
#swc-example .wrap:has(> .wrap-inner),
#swc-workspace .swc-actions button, #swc-examples > button {
    height: 40px; min-height: 40px; max-height: 40px; box-sizing: border-box;
}
#swc-workspace .swc-purpose textarea { white-space: pre; overflow: auto hidden; }
#swc-workspace .swc-metadata .wrap:has(> .wrap-inner) { padding-inline: 10px 32px; }
#swc-workspace .swc-metadata .wrap-inner { position: static; }
#swc-workspace .swc-metadata .secondary-wrap { min-width: 0; }
#swc-workspace .swc-metadata .icon-wrap { right: 10px; width: 16px; }
#swc-workspace .swc-metadata input[role="combobox"] { margin-inline: 0; }
#swc-workspace .swc-metadata input, #swc-example input {
    min-width: 0; text-overflow: ellipsis;
}
#swc-workspace .swc-actions { height: 40px; flex: 0 0 40px; gap: 8px; margin-top: auto; }
#swc-workspace .swc-actions button, #swc-examples button {
    color: var(--swc-ink); border: 1px solid var(--swc-control-border);
    border-radius: 10px; white-space: nowrap;
}
#swc-workspace .swc-actions button, #swc-examples button, :is(#swc-edit-raw, #swc-edit-final) {
    background: linear-gradient(180deg, #ffffff 0%, #edf3fa 100%);
    box-shadow: 0 1px 2px rgba(20, 34, 56, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.96);
    transition: background 150ms ease, box-shadow 150ms ease, transform 120ms ease;
}
#swc-workspace .swc-actions button:enabled:hover, #swc-examples button:enabled:hover,
:is(#swc-edit-raw, #swc-edit-final):enabled:hover {
    background: linear-gradient(180deg, #ffffff 0%, #e5eefb 100%);
    box-shadow: 0 2px 5px rgba(20, 34, 56, 0.10), inset 0 1px 0 rgba(255, 255, 255, 0.96);
}
#swc-workspace .swc-actions button.swc-primary:enabled {
    background: linear-gradient(180deg, #2c69e8 0%, #1e54cc 100%);
    color: white; border-color: #1c4ec0;
    box-shadow: 0 3px 10px rgba(37, 99, 235, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.24);
}
#swc-workspace .swc-actions button.swc-primary:enabled:hover {
    background: linear-gradient(180deg, #265fd4 0%, #1948b5 100%);
    border-color: #1640a1;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.24);
}
#swc-workspace .swc-actions button:disabled {
    background: #edf2f9; color: var(--swc-muted); border-color: var(--swc-control-border);
    box-shadow: none; opacity: .63;
}
#swc-workspace .swc-actions button:enabled:focus-visible,
#swc-workspace .swc-actions button.swc-primary:enabled:focus-visible,
#swc-examples button:enabled:focus-visible, :is(#swc-edit-raw, #swc-edit-final):enabled:focus-visible {
    outline: 2px solid #2563eb; outline-offset: 2px; box-shadow: var(--swc-focus);
}

#swc-workspace #swc-result {
    height: 154px; flex: 0 0 154px; min-height: 0; box-sizing: border-box;
    overflow: hidden auto !important; overflow-wrap: anywhere;
    background: var(--swc-control) !important;
    border: 1px solid var(--swc-control-border) !important; border-radius: 10px;
}
#swc-workspace #swc-result .html-container { height: 100%; }
#swc-workspace #swc-result:has(.swc-placeholder) { border-style: dashed !important; }
.swc-placeholder {
    height: 100%; display: grid; place-items: center; margin: 0; padding: 14px;
    box-sizing: border-box; color: var(--swc-muted); text-align: center;
}
.swc-result, .swc-skeleton { padding: 12px 14px; font-size: 13px; }
.swc-result p, .swc-result ul { margin: 6px 0 0; }
.swc-result ul { padding-left: 19px; }
.swc-result li + li { margin-top: 5px; }
.swc-review, .swc-receipt.swc-warn { color: #7a4b15; }
.swc-receipt.swc-ok { color: #0f513f; }
.swc-mark { background: #fde9cf; color: #7a4b15; border-radius: 4px; padding: 0 2px; }
.swc-mark.swc-sev-high { background: #fdecec; color: #8f2d24; }
.swc-badge {
    display: inline-grid; place-items: center; min-width: 1.4em; height: 1.4em; padding-inline: .2em;
    border-radius: 50%; background: #a15a12; color: #fff;
    font-size: .75em; font-weight: 700; line-height: 1; box-sizing: border-box;
}
.swc-badge.swc-sev-high { background: #c53b2d; }
.swc-mark .swc-badge { margin-inline-start: .2em; }
.swc-diff-replace { background: #e5f4ed; color: #0f513f; border-radius: 4px; padding: 0 2px; }
.swc-diff-omitted {
    display: inline-block; background: #e9eff8; border: 1px dashed #b4c5dc; color: var(--swc-muted);
    border-radius: 999px; padding: 0 6px; font-size: .88em; white-space: nowrap;
}
:is(.swc-diff-replace, .swc-diff-omitted) .swc-badge { margin-inline-start: .2em; }
.swc-reasons { list-style: none; padding: 0; margin: 0; }
.swc-reasons .swc-badge { vertical-align: baseline; }
.swc-kept { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.swc-kept-tag { color: var(--swc-muted); font-weight: 600; }
.swc-skeleton-bar, .swc-skeleton-lines span {
    display: block; border-radius: 999px;
    background: linear-gradient(100deg, #e7eef8 25%, #f2f6fc 50%, #e7eef8 75%);
    background-size: 220% 100%;
    animation: swc-shimmer 2.1s linear infinite;
}
.swc-skeleton-bar { height: 4px; margin-bottom: 21px; }
.swc-skeleton-lines { display: grid; gap: 10px; }
.swc-skeleton-lines span { height: 10px; width: 82%; }
.swc-skeleton-lines span:nth-child(2) { width: 69%; }
.swc-skeleton-lines span:nth-child(3) { width: 76%; }
.swc-skeleton p { color: var(--swc-muted); margin: 18px 0 0; }
@keyframes swc-shimmer { to { background-position: -220% 0; } }
@keyframes swc-pulse { 50% { opacity: .35; } }
@media (prefers-reduced-motion: reduce) {
    .swc-pill.swc-loading::before, .swc-skeleton-bar, .swc-skeleton-lines span { animation: none; }
}
#swc-workspace .swc-ack-row {
    height: 24px; flex: 0 0 24px;
}
#swc-workspace .swc-ack-row label { min-height: 24px; align-items: center; }
#swc-workspace .swc-ack-row input { accent-color: var(--swc-teal); }
#swc-workspace .swc-footer {
    height: 44px; flex: 0 0 44px; display: flex; align-items: center;
    font-size: 12.5px; line-height: 17px; color: var(--swc-muted);
}
.swc-footer p { margin: 0; color: var(--swc-muted); overflow-wrap: anywhere; }
@media (max-width: 1023px) {
    #swc-workspace { flex-direction: column; }
    #swc-transfer-slot { padding-top: 0; width: 100% !important; align-items: center; }
}
@media (max-width: 680px) {
    #swc-shell { padding-inline: 10px; }
    #swc-topbar { gap: 6px; }
    .swc-brand span { display: none; }
    #swc-workspace > .swc-card { padding: 12px; }
}
@media (max-width: 360px) {
    #swc-examples > button { padding-inline: 8px; }
}
"""



class _Workspace(gr.Blocks):
    def launch(self, *args, css: str | None = None, **kwargs):
        # Gradio 6 applies app-wide CSS at launch.
        kwargs.setdefault("footer_links", [])
        kwargs.setdefault("run_history", False)
        return super().launch(*args, css=_CSS if css is None else f"{_CSS}\n{css}", **kwargs)


def build_demo(controller: WebUIController | None = None) -> gr.Blocks:
    controller = controller if controller is not None else create_default_controller()
    defaults = controller.clear(controller.new_state())
    options = {"api_visibility": "private", "show_progress": "hidden"}

    def status_header(current: _State) -> str:
        title, tone = current.check_status
        return (
            '<div class="swc-header">'
            f'<span class="swc-pill swc-{tone}" role="status">{escape(title)}</span></div>'
        )

    def annotated_box(elem_id: str, label: str) -> gr.HTML:
        label_id = f"{elem_id}-label"
        return gr.HTML(
            "", label=label, elem_id=elem_id, visible=False, apply_default_css=False,
            html_template=(
                f'<span id="{label_id}" class="swc-field-label">${{label}}</span>'
                f'<div class="swc-annotated-surface" role="region" aria-labelledby="{label_id}" '
                'tabindex="0">${value}</div>'
            ),
        )

    with _Workspace(title="分享有界", analytics_enabled=False) as demo:
        state = gr.State(value=controller.new_state(), delete_callback=controller.clear)
        # Capture just the revision in the chained request. The original text stays in session state.
        revision = gr.Number(precision=0, visible=False)
        copy_payload = gr.Textbox(visible=False)
        with gr.Column(elem_id="swc-shell"):
            with gr.Row(elem_id="swc-topbar"):
                gr.HTML(
                    '<div class="swc-brand"><h1>分享有界</h1><span>本地模型 · 原文不出端</span></div>',
                    elem_id="swc-brand",
                )
                with gr.Row(elem_id="swc-examples"):
                    example = gr.Dropdown(
                        list(_EXAMPLES), value=next(iter(_EXAMPLES)), label="示例",
                        show_label=False, filterable=False, container=False,
                        min_width=165, elem_id="swc-example",
                    )
                    load = gr.Button("载入示例", variant="secondary", min_width=76, scale=0)
            with gr.Row(equal_height=False, elem_id="swc-workspace"):
                with gr.Column(scale=1, elem_classes="swc-card"):
                    with gr.Row(elem_classes="swc-header-slot"):
                        gr.HTML('<div class="swc-header"><h2>输入与情境</h2></div>')
                        edit_raw = gr.Button(
                            "编辑原文", variant="secondary", visible=False,
                            elem_id="swc-edit-raw", min_width=0, scale=0,
                        )
                    with gr.Column(elem_classes="swc-primary-slot", min_width=0):
                        raw = gr.Textbox(label="待分享原文", lines=5, max_lines=5, elem_id="swc-raw")
                        annotated = annotated_box("swc-raw-annotated", _ANNOTATED_LABEL)
                    with gr.Column(elem_classes=["swc-context", "swc-metadata"], min_width=0):
                        purpose = gr.Textbox(
                            label="分享目的", lines=1, max_lines=1, min_width=0, elem_classes="swc-purpose",
                        )
                        with gr.Row(elem_classes="swc-fields"):
                            audience = gr.Dropdown(
                                [(label, key.value) for key, label in _AUDIENCES.items()],
                                value=defaults.audience_scope, label="受众范围",
                                filterable=False, min_width=0, scale=1,
                            )
                            authorization = gr.Dropdown(
                                [(label, key.value) for key, label in _AUTHORIZATIONS.items()],
                                value=defaults.authorization, label="授权状态",
                                filterable=False, min_width=0, scale=1,
                            )
                        target = gr.Dropdown(
                            [(_CHANNELS[alias], alias) for alias in controller.group_aliases],
                            value=defaults.target_group_alias, label="目标渠道",
                            filterable=False, min_width=0,
                        )
                    with gr.Row(elem_classes="swc-actions"):
                        clear = gr.Button("清空", variant="secondary", scale=1, min_width=62)
                        check = gr.Button("开始隐私检查", variant="primary", scale=3, elem_classes="swc-primary")
                    gr.HTML(
                        "<p>本机 Ollama 推理 · 仅用户确认后的最终稿可复制或发送</p>",
                        elem_classes="swc-footer",
                    )
                with gr.Column(elem_id="swc-transfer-slot", scale=0, min_width=36):
                    recheck_final = gr.Button(
                        "←", variant="secondary", interactive=False,
                        elem_id="swc-recheck-final", min_width=34, scale=0,
                    )
                with gr.Column(scale=1, elem_classes="swc-card"):
                    with gr.Row(elem_classes=["swc-header-slot", "swc-final-header"]):
                        gr.HTML('<div class="swc-header"><h2>建议修改与确认发送</h2></div>', min_width=0)
                        edit_final = gr.Button(
                            "微调终稿", variant="secondary", visible=False,
                            elem_id="swc-edit-final", min_width=0, scale=0,
                        )
                        header = gr.HTML(
                            status_header(controller.new_state()), elem_classes="swc-status-slot", min_width=0,
                        )
                    with gr.Column(elem_classes="swc-primary-slot", min_width=0):
                        final = gr.Textbox(
                            label="最终发送稿（可微调）", lines=5, max_lines=5, interactive=False, elem_id="swc-final",
                        )
                        final_annotated = annotated_box("swc-final-annotated", "最终发送稿（已标出改动）")
                    with gr.Column(elem_classes="swc-context", min_width=0):
                        with gr.Column(elem_classes="swc-rationale", min_width=0):
                            gr.HTML("<span>修改依据</span>", elem_classes="swc-field-label")
                            result = gr.HTML(_PLACEHOLDER, elem_id="swc-result")
                        with gr.Row(elem_classes="swc-ack-row"):
                            acknowledged = gr.Checkbox(label="我已核对最终稿内容与目标渠道", interactive=False)
                    with gr.Row(elem_classes="swc-actions"):
                        confirm = gr.Button("确认并锁定", variant="secondary", interactive=False, min_width=0)
                        send = gr.Button(
                            _delivery_label(defaults.target_group_alias), variant="primary", interactive=False,
                            elem_classes="swc-primary", min_width=0,
                        )
                    delivery = gr.HTML(_DEFAULT_RECEIPT, elem_id="swc-receipt", elem_classes="swc-footer")

        def recheck_interactivity(current: _State, draft_text: str | None = None) -> dict:
            text = current.final_text if draft_text is None else draft_text
            return gr.update(interactive=bool(text.strip()) and not current.checking)

        def draft_editor(current: _State, *, update_text: bool = True) -> dict:
            awaiting_review = current.draft_id is None and bool(current.final_text.strip())
            editable = (current.draft_id is not None or awaiting_review) and not current.sending
            props = {
                "interactive": editable,
                "visible": not current.final_annotated_html,
                "label": "待复查稿" if awaiting_review else "最终发送稿",
            }
            if update_text:
                props["value"] = current.final_text
            return gr.update(**props)

        def revised_preview(current: _State) -> tuple:
            visible = bool(current.final_annotated_html)
            return gr.update(value=current.final_annotated_html, visible=visible), gr.update(visible=visible)

        def right(
            current: _State, *, update_text: bool = True, target_alias: str | None = None,
            draft_text: str | None = None,
        ) -> tuple:
            can_send = current.can_send
            return (
                status_header(current),
                current.result_html,
                draft_editor(current, update_text=update_text),
                gr.update(value=current.user_acknowledged, interactive=current.can_confirm),
                gr.update(interactive=current.can_confirm),
                gr.update(interactive=can_send, value=_delivery_label(target_alias))
                if target_alias is not None else gr.update(interactive=can_send),
                current.delivery_html or (_LOCKED_RECEIPT if can_send else _DEFAULT_RECEIPT),
                gr.update(
                    interactive=not current.checking,
                    value="检查中…" if current.checking else "开始隐私检查",
                ),
                recheck_interactivity(current, draft_text),
            )

        def original(current: _State) -> tuple:
            visible = bool(current.annotated_html)
            return (
                gr.update(visible=not visible),
                gr.update(value=current.annotated_html, visible=visible),
                gr.update(visible=visible),
            )

        def form(values: _Input, current: _State) -> tuple:
            _, annotation, edit_button = original(current)
            return (
                gr.update(value=values.raw_text, visible=True), values.purpose, values.audience_scope,
                values.authorization, values.target_group_alias,
                *right(current, target_alias=values.target_group_alias),
                annotation, edit_button, *revised_preview(current),
            )

        def start_check(current: _State, *values) -> tuple:
            expected_revision = controller.start_check(current, *values)
            return (*right(current), *original(current), *revised_preview(current), expected_revision)

        def on_recheck_start(current: _State, text: str, *context) -> tuple:
            if not text.strip():
                # An empty click must not chain into another check's revision.
                return (gr.skip(), None, *((gr.skip(),) * (len(recheck_outputs) - 2)))
            expected_revision = controller.start_check(current, text, *context)
            _, annotation, edit_button = original(current)
            *controls, recheck_button = right(current)
            return (
                current, expected_revision, gr.update(value=text, visible=True),
                annotation, edit_button, recheck_button, *controls, *revised_preview(current),
            )

        def finish_check(current: _State, expected_revision: int | None) -> tuple:
            if not controller.finish_check(current, expected_revision):
                return (gr.skip(),) * len(check_outputs)
            return (*right(current), *original(current), *revised_preview(current))

        def confirm_text(current: _State, text: str, alias: str | None, checked: bool) -> tuple:
            controller.confirm(current, text, alias, checked)
            return right(current, update_text=False, draft_text=text)

        def send_text(current: _State, text: str, alias: str | None) -> Iterator[tuple]:
            for payload in controller.send_updates(current, text, alias):
                yield (*right(current, update_text=False, draft_text=text), payload)

        def apply_edit(
            current: _State, text: str, alias: str | None, *, invalidate_unlocked: bool = False
        ) -> tuple:
            if controller.invalidate_if_changed(
                current, text, alias, invalidate_unlocked=invalidate_unlocked
            ):
                return right(current, update_text=False, target_alias=alias, draft_text=text)
            return (*((gr.skip(),) * (len(right_outputs) - 1)), recheck_interactivity(current, text))

        def user_edit(current: _State, text: str, alias: str | None) -> tuple:
            return apply_edit(current, text, alias, invalidate_unlocked=True)

        def reset(current: _State) -> tuple:
            controller.clear(current)
            return (*right(current), *original(current), *revised_preview(current))

        def edit_original(current: _State, text: str) -> tuple:
            controller.edit_original(current)
            return (*right(current, update_text=False, draft_text=text), *original(current), *revised_preview(current))

        def edit_revised(current: _State) -> tuple:
            controller.edit_final(current)
            return (draft_editor(current, update_text=False), *revised_preview(current))

        def withdraw(current: _State, checked: bool, text: str) -> tuple:
            if not checked:
                controller.invalidate(current)
                return right(current, update_text=False, draft_text=text)
            return (gr.skip(),) * len(right_outputs)

        form_inputs = [raw, purpose, audience, authorization, target]
        right_outputs = [header, result, final, acknowledged, confirm, send, delivery, check, recheck_final]
        preview_outputs = [final_annotated, edit_final]
        check_outputs = [*right_outputs, raw, annotated, edit_raw, *preview_outputs]
        form_outputs = [*form_inputs, *right_outputs, annotated, edit_raw, *preview_outputs]
        recheck_outputs = [state, revision, raw, annotated, edit_raw, recheck_final,
                           *right_outputs[:-1], *preview_outputs]
        load.click(lambda current, name: form(controller.load_example(current, name), current),
                   [state, example], form_outputs, queue=False, **options)
        clear.click(lambda current: form(controller.clear(current), current),
                    state, form_outputs, queue=False, **options)
        check.click(
            start_check, [state, *form_inputs], [*check_outputs, revision], queue=False, **options,
        ).success(finish_check, [state, revision], check_outputs, **options)
        recheck_final.click(
            on_recheck_start, [state, final, purpose, audience, authorization, target],
            recheck_outputs, queue=False, **options,
        ).success(finish_check, [state, revision], check_outputs, **options)
        edit_raw.click(edit_original, [state, final], check_outputs, queue=False, **options)
        edit_final.click(edit_revised, state, [final, *preview_outputs], queue=False, **options)
        for component in (raw, purpose, audience, authorization):
            component.input(reset, state, check_outputs, queue=False, **options)
        edit_inputs = [state, final, target]
        final.input(user_edit, edit_inputs, right_outputs, queue=False, trigger_mode="always_last", **options)
        # Gradio also emits change for value updates. The controller compares the
        # incoming values with the confirmed snapshot before revoking a token.
        final.change(apply_edit, edit_inputs, right_outputs, queue=False, **options)
        target.input(user_edit, edit_inputs, right_outputs, queue=False, trigger_mode="always_last", **options)
        acknowledged.input(withdraw, [state, acknowledged, final], right_outputs, queue=False, **options)
        confirm.click(confirm_text, [state, final, target, acknowledged], right_outputs, queue=False, **options)
        send.click(send_text, [state, final, target], [*right_outputs, copy_payload], **options).success(
            None, copy_payload, js=_COPY_TO_CLIPBOARD, queue=False, **options,
        )
    return demo


if __name__ == "__main__":
    build_demo().launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        show_error=False,
        ssr_mode=False,
    )
