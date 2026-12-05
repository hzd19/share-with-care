"""Local Gradio workspace for checking and forwarding campus messages."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from html import escape
import os
from pathlib import Path
import re
import sys
from threading import Lock

import gradio as gr

# Support both direct script execution and importing the app package.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.confirmation import ConfirmationError, ConfirmationManager
from core.llm_client import OllamaPrivacyClient, load_ollama_config_from_env
from core.privacy_engine import PrivacyEngine
from core.schemas import (
    AudienceScope,
    AuthorizationStatus,
    CheckRequest,
    CheckResponse,
    CheckStatus,
    ConfirmRequest,
    ConfirmToken,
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
_GROUPS = {"staff": "工作人员测试群 (staff)", "public": "模拟公开大群 (public)"}
_PLACEHOLDER = '<p class="swc-placeholder">开始隐私检查后，结果将在这里显示。</p>'
_LOADING = '<p class="swc-placeholder">正在检查…</p>'
_CONFIRMATION_CHANGED = "内容或目标群已变更，请重新确认"
_RECEIPTS = {
    SendStatus.SENT: "已发送至飞书，请在目标群核对。",
    SendStatus.REJECTED: "发送未执行，请核对最终稿和目标群后重新确认。",
    SendStatus.UNKNOWN: "发送结果未明，请先在飞书目标群人工核查，勿直接重发。",
    SendStatus.FAILED: "发送失败，请核对目标群后重新确认。",
}
_WEBHOOK_URL = re.compile(r"""https?://[^\s<>"']*(?:webhook|/bot/v2/hook/)[^\s<>"']*""", re.I)


@dataclass(frozen=True)
class _Input:
    raw_text: str = ""
    purpose: str = ""
    audience_scope: AudienceScope = AudienceScope.STAFF_INTERNAL
    authorization: AuthorizationStatus = AuthorizationStatus.UNKNOWN
    target_group_alias: str | None = None


_EXAMPLES = {
    "活动集合登记": _Input(
        "志愿活动周六09:00在图书馆东门集合。虚构同学小禾负责签到，"
        "模拟学号 2099000001，仅用于演示。",
        "通知工作人员集合时间、地点和签到安排",
        AudienceScope.STAFF_INTERNAL,
        AuthorizationStatus.UNKNOWN,
        "staff",
    ),
    "跨组任务交接": _Input(
        "周五16:00前请乙组接手海报校对，定稿上传到课程共享文件夹。"
        "虚构组员小岚因偏头痛请假。",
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
    final_text: str = ""
    result_html: str = _PLACEHOLDER
    delivery_html: str = ""
    user_acknowledged: bool = False
    confirm_token: ConfirmToken | None = None
    checking: bool = False
    sending: bool = False
    delivery_status: SendStatus | None = None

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
    ) -> None:
        self.engine = engine
        self.confirmation_manager = confirmation_manager
        self.sender = sender
        self.group_aliases = tuple(alias for alias in group_aliases if alias in _GROUPS)
        self._private_values = tuple(sorted(filter(None, private_values), key=len, reverse=True))
        self._lock = Lock()

    def _safe_text(self, value: str) -> str:
        value = _WEBHOOK_URL.sub("［已隐藏］", value)
        for secret in self._private_values:
            value = value.replace(secret, "［已隐藏］")
        return value

    def _escape(self, value: str) -> str:
        return escape(self._safe_text(value))

    def _result(self, response: CheckResponse, passed: bool) -> str:
        def items(values: Iterable[str]) -> str:
            return "".join(f"<li>{self._escape(value)}</li>" for value in values)

        status = response.status
        if status is CheckStatus.NEEDS_CLARIFICATION:
            title, tone = "需补充情境", "warn"
            details = f"<ul>{items(response.clarification_questions)}</ul>"
        elif status is CheckStatus.BLOCKED_ERROR:
            title, tone = "检查未完成", "error"
            details = "<p>请重新开始隐私检查。</p>"
        else:
            title = "检查通过" if status is CheckStatus.PASS_READY else "建议采用修改稿"
            tone = "ok"
            if not passed:
                title, tone = "复查未通过", "error"
            details = ""
            for label, tags in (("保留", response.kept_summary), ("省略", response.omitted_summary)):
                if tags:
                    chips = "".join(f"<span>{self._escape(tag)}</span>" for tag in tags)
                    details += f'<div class="swc-tags"><b>{escape(label)}</b>{chips}</div>'
            review = response.review
            risks = response.risks + (review.residual_risks if review and not passed else [])
            if risks:
                details += "<ul>" + items(f"{risk.span_text} · {risk.reason}" for risk in risks) + "</ul>"
            if review and review.info_loss_warnings:
                details += f'<ul class="swc-review">{items(review.info_loss_warnings)}</ul>'
        return (
            f'<div class="swc-result swc-{tone}">'
            f'<strong class="swc-badge">{escape(title)}</strong>{details}</div>'
        )

    def new_state(self) -> _State:
        return _State()

    def _invalidate(self, state: _State) -> None:
        if state.draft_id is not None:
            self.confirmation_manager.invalidate_draft(state.draft_id)
        state.confirm_token = None
        state.user_acknowledged = False

    def invalidate(self, state: _State) -> None:
        with self._lock:
            self._invalidate_input(state)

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
        state.final_text = ""
        state.result_html = _PLACEHOLDER
        state.delivery_html = ""
        state.delivery_status = None
        state.checking = False
        state.sending = False

    def clear(self, state: _State) -> _Input:
        with self._lock:
            self._reset(state)
        return _Input(target_group_alias=next(iter(self.group_aliases), None))

    def load_example(self, state: _State, name: str) -> _Input:
        self.clear(state)
        example = _EXAMPLES.get(name, _Input())
        if example.target_group_alias not in self.group_aliases:
            return _Input(example.raw_text, example.purpose, example.audience_scope, example.authorization)
        return example

    def check_updates(
        self,
        state: _State,
        raw_text: str,
        purpose: str,
        audience_scope: str,
        authorization: str,
        target_group_alias: str | None,
    ) -> Iterator[None]:
        with self._lock:
            self._reset(state)
            revision = state.revision
            state.checking = True
            state.result_html = _LOADING
        try:
            yield
            try:
                if raw_text.strip():
                    response = self.engine.check(
                        CheckRequest(
                            raw_text=raw_text,
                            context=ShareContext(
                                purpose=purpose,
                                audience_scope=audience_scope,
                                authorization=authorization,
                                target_group_alias=(
                                    target_group_alias if target_group_alias in self.group_aliases else None
                                ),
                            ),
                        )
                    )
                else:
                    response = CheckResponse(
                        status=CheckStatus.NEEDS_CLARIFICATION,
                        clarification_questions=["请输入待分享原文。"],
                    )
                final_text = self._safe_text(response.revised_text or "")
                passed = (
                    response.status in (CheckStatus.PASS_READY, CheckStatus.REVISION_SUGGESTED)
                    and response.review is not None
                    and response.review.passed
                    and bool(final_text.strip())
                )
                result_html = self._result(response, passed)
                with self._lock:
                    if revision == state.revision:
                        if passed:
                            self.confirmation_manager.register_draft(response)
                            state.draft_id = response.draft_id
                            state.final_text = final_text
                        state.result_html = result_html
            except Exception:
                with self._lock:
                    if revision == state.revision:
                        response = CheckResponse(status=CheckStatus.BLOCKED_ERROR)
                        state.result_html = self._result(response, False)
        finally:
            with self._lock:
                if revision == state.revision:
                    state.checking = False
                    if state.result_html == _LOADING:
                        state.result_html = _PLACEHOLDER
        yield

    def check(
        self,
        state: _State,
        raw_text: str,
        purpose: str,
        audience_scope: str,
        authorization: str,
        target_group_alias: str | None,
    ) -> None:
        for _ in self.check_updates(
            state, raw_text, purpose, audience_scope, authorization, target_group_alias
        ):
            pass

    def _receipt(self, state: _State, status: SendStatus, message: str | None = None) -> None:
        tone = "ok" if status is SendStatus.SENT else "warn"
        state.delivery_status = status
        state.delivery_html = (
            f'<p class="swc-receipt swc-{tone}" role="status">'
            f'<strong>{escape(status.name)}</strong> · {escape(message or _RECEIPTS[status])}</p>'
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
            except ValueError:
                self._receipt(state, SendStatus.REJECTED, "请核对最终稿和目标群，并勾选确认。")
                return
            state.final_text = final_text
            state.user_acknowledged = True
            state.delivery_status = None
            state.delivery_html = ""

    def send_updates(
        self, state: _State, final_text: str, target_group_alias: str | None
    ) -> Iterator[None]:
        with self._lock:
            token = state.confirm_token if state.can_send else None
            if token is not None:
                confirmed_text = state.final_text
                state.confirm_token = None
                state.user_acknowledged = False
                state.sending = True
                draft_id = token.draft_id
                revision = state.revision
            elif state.confirm_token is not None:
                self._invalidate(state)
                self._receipt(state, SendStatus.REJECTED)
        if token is None:
            yield
            return

        status = SendStatus.REJECTED
        try:
            # Disable Send in the browser before the webhook request begins.
            yield
            if final_text == confirmed_text and target_group_alias == token.target_group_alias:
                request = SendRequest(
                    token_id=token.token_id, final_text=final_text, target_group_alias=target_group_alias
                )
                status = SendStatus.UNKNOWN
                try:
                    status = SendStatus(self.sender.send(request, self.confirmation_manager).status)
                except Exception:
                    # An unexpected transport error may occur after Feishu accepted the message.
                    pass
        finally:
            with self._lock:
                self.confirmation_manager.invalidate_draft(draft_id)
                if revision == state.revision:
                    state.sending = False
                    self._receipt(state, status)
        yield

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
        ConfirmationManager(groups),
        FeishuWebhookSender(groups),
        groups,
        private_values=private_values,
    )


_CSS = """
.gradio-container {
    --swc-bg: #f5f6f2;
    --swc-surface: #ffffff;
    --swc-ink: #172b36;
    --swc-muted: #586a73;
    --swc-teal: #12685b;
    --swc-teal-hover: #0e5248;
    --swc-border: #dce3dd;
    --swc-warn-bg: #fdf3e7;
    --swc-warn-border: #e0b47c;
    --swc-warn-ink: #7a4b15;
    --swc-ok-bg: #ebf5ee;
    --swc-ok-border: #b7d7c0;
    --swc-ok-ink: #125444;
    --body-background-fill: var(--swc-bg);
    --body-text-color: var(--swc-ink);
    --block-label-text-color: var(--swc-muted);
    --input-background-fill: var(--swc-surface);
    --input-border-color: var(--swc-border);
    --body-text-color-subdued: var(--swc-muted);
    --background-fill-primary: var(--swc-surface);
    --background-fill-secondary: #eef2ee;
    --border-color-primary: var(--swc-border);
    --layout-gap: 14px;
    --font: "PingFang SC", "Microsoft YaHei", -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--swc-bg) !important;
    color: var(--swc-ink);
    font-family: var(--font);
}
.gradio-container footer { display: none !important; }
#swc-shell { width: 100%; max-width: 1240px; margin: auto; padding: 14px 20px; }
#swc-topbar, #swc-workspace .swc-actions { flex-wrap: nowrap; align-items: center; }
#swc-topbar { justify-content: space-between; height: 44px; margin-bottom: 2px; }
#swc-brand { flex: 1 1 auto !important; min-width: 0 !important; }
.swc-brand { display: flex; gap: 10px; align-items: center; white-space: nowrap; }
.swc-brand h1 { margin: 0; font-size: 18px; font-weight: 700; color: var(--swc-ink); }
.swc-brand span {
    overflow: hidden; text-overflow: ellipsis; font-size: 12px; padding: 3px 9px;
    color: var(--swc-muted); border: 1px solid var(--swc-border); border-radius: 999px;
}
#swc-examples { flex: 0 0 auto !important; width: auto !important; height: auto; align-items: center; gap: 8px; flex-wrap: nowrap; }
#swc-example { flex: 0 0 165px !important; width: 165px !important; min-width: 165px !important; }
#swc-example, #swc-examples > button { height: 36px; white-space: nowrap; }
#swc-examples > button { flex: 0 0 auto !important; width: auto !important; padding: 0 14px; }
#swc-example .wrap { height: 100%; }
#swc-workspace { gap: 18px; min-height: 72vh; flex-wrap: nowrap; align-items: stretch; }
.swc-card {
    padding: 18px; gap: 12px; min-width: 0 !important; background: var(--swc-surface);
    border: 1px solid var(--swc-border); border-radius: 14px;
}
.swc-card h2 { margin: 0 0 2px; font-size: 17px; font-weight: 700; color: var(--swc-ink); }
.swc-fields { flex-wrap: nowrap; }
.swc-fields input { min-width: 0; text-overflow: ellipsis; }
.swc-actions { gap: 8px; }
.swc-actions button, #swc-examples button {
    min-height: 36px; background: #eef2ee; color: var(--swc-ink);
    border: 1px solid var(--swc-border); box-shadow: none;
}
.swc-actions button:hover, #swc-examples button:hover { background: #e4ebe5; }
.swc-actions button.swc-primary {
    background: var(--swc-teal); color: white; border: 1px solid var(--swc-teal);
}
.swc-actions button.swc-primary:hover { background: var(--swc-teal-hover); }
.swc-actions button:disabled, .swc-actions button:disabled:hover {
    background: #eef2ee; color: var(--swc-muted); opacity: .63; border-color: var(--swc-border);
}
.swc-card textarea { resize: vertical; }
#swc-result {
    height: auto; min-height: 132px; max-height: 240px; overflow-y: auto;
    overflow-wrap: anywhere;
}
.swc-placeholder, .swc-result, .swc-receipt {
    margin: 0; padding: 10px 12px; border: 1px solid var(--swc-border); border-radius: 8px;
}
.swc-placeholder { color: var(--swc-muted); background: var(--swc-bg); }
.swc-ok { background: var(--swc-ok-bg); color: var(--swc-ok-ink); border-color: var(--swc-ok-border); }
.swc-warn { background: var(--swc-warn-bg); color: var(--swc-warn-ink); border-color: var(--swc-warn-border); }
.swc-error { background: #fff0ee; color: #84382e; border-color: #eac2bc; }
.swc-badge { display: inline-block; border-radius: 999px; background: #ffffffb3; padding: 2px 8px; }
.swc-result p, .swc-result ul { margin: 6px 0 0; }
.swc-result ul { padding-left: 20px; }
.swc-review { color: var(--swc-warn-ink); }
.swc-tags { display: flex; gap: 5px; flex-wrap: wrap; align-items: baseline; margin-top: 6px; }
.swc-tags span { background: var(--swc-surface); border-radius: 6px; padding: 1px 6px; }
.swc-receipt { padding-block: 6px; }
@media (max-width: 680px) {
    #swc-shell { padding: 10px; }
    #swc-workspace { flex-direction: column; }
    #swc-topbar { gap: 6px; }
    .swc-brand span { display: none; }
    .swc-card { padding: 12px; }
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

    with _Workspace(title="分享有界", analytics_enabled=False) as demo:
        state = gr.State(value=controller.new_state(), delete_callback=controller.clear)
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
                        min_width=155, elem_id="swc-example",
                    )
                    load = gr.Button("载入示例", variant="secondary", min_width=76, scale=0)
            with gr.Row(equal_height=False, elem_id="swc-workspace"):
                with gr.Column(scale=48, elem_classes="swc-card"):
                    gr.HTML("<h2>输入与情境</h2>")
                    raw = gr.Textbox(label="待分享原文", lines=5, max_lines=5)
                    with gr.Row(elem_classes="swc-fields"):
                        purpose = gr.Textbox(label="分享目的", lines=1, min_width=0)
                        audience = gr.Dropdown(
                            [(label, key.value) for key, label in _AUDIENCES.items()],
                            value=defaults.audience_scope.value, label="受众范围",
                            filterable=False, min_width=0,
                        )
                    with gr.Row(elem_classes="swc-fields"):
                        authorization = gr.Dropdown(
                            [(label, key.value) for key, label in _AUTHORIZATIONS.items()],
                            value=defaults.authorization.value, label="授权状态",
                            filterable=False, min_width=0,
                        )
                        target = gr.Dropdown(
                            [(_GROUPS[alias], alias) for alias in controller.group_aliases],
                            value=defaults.target_group_alias, label="目标飞书群",
                            filterable=False, min_width=0,
                        )
                    with gr.Row(elem_classes="swc-actions"):
                        check = gr.Button("开始隐私检查", variant="primary", scale=3, elem_classes="swc-primary")
                        clear = gr.Button("清空", variant="secondary", scale=1, min_width=62)
                with gr.Column(scale=52, elem_classes="swc-card"):
                    gr.HTML("<h2>检查结果与确认发送</h2>")
                    result = gr.HTML(_PLACEHOLDER, elem_id="swc-result")
                    final = gr.Textbox(label="最终发送稿（可微调）", lines=4, max_lines=4, interactive=False)
                    acknowledged = gr.Checkbox(label="我已核对最终稿内容与目标群", interactive=False)
                    with gr.Row(elem_classes="swc-actions"):
                        confirm = gr.Button("确认并锁定", variant="secondary", interactive=False, min_width=0)
                        send = gr.Button(
                            "发送至飞书测试群", variant="primary", interactive=False,
                            elem_classes="swc-primary", min_width=0,
                        )
                    delivery = gr.HTML("")

        def right(current: _State, *, update_text: bool = True) -> tuple:
            editable = current.draft_id is not None and not current.sending
            return (
                current.result_html,
                gr.update(value=current.final_text, interactive=editable)
                if update_text else gr.update(interactive=editable),
                gr.update(value=current.user_acknowledged, interactive=current.can_confirm),
                gr.update(interactive=current.can_confirm),
                gr.update(interactive=current.can_send),
                current.delivery_html,
                current,
            )

        def form(values: _Input, current: _State) -> tuple:
            return (
                values.raw_text, values.purpose, values.audience_scope.value,
                values.authorization.value, values.target_group_alias, *right(current),
            )

        def run_check(current: _State, *values) -> Iterator[tuple]:
            for _ in controller.check_updates(current, *values):
                yield (*right(current), gr.update(interactive=not current.checking))

        def confirm_text(current: _State, text: str, alias: str | None, checked: bool) -> tuple:
            controller.confirm(current, text, alias, checked)
            return right(current, update_text=False)

        def send_text(current: _State, text: str, alias: str | None) -> Iterator[tuple]:
            for _ in controller.send_updates(current, text, alias):
                yield right(current, update_text=False)

        def invalidate(current: _State) -> tuple:
            controller.invalidate(current)
            return right(current, update_text=False)

        def apply_edit(
            current: _State, text: str, alias: str | None, *, invalidate_unlocked: bool = False
        ) -> tuple:
            if controller.invalidate_if_changed(
                current, text, alias, invalidate_unlocked=invalidate_unlocked
            ):
                return right(current, update_text=False)
            return (gr.skip(),) * len(right_outputs)

        def user_edit(current: _State, text: str, alias: str | None) -> tuple:
            return apply_edit(current, text, alias, invalidate_unlocked=True)

        def reset(current: _State) -> tuple:
            controller.clear(current)
            return right(current)

        def withdraw(current: _State, checked: bool) -> tuple:
            if not checked:
                return invalidate(current)
            return (gr.skip(),) * len(right_outputs)

        form_inputs = [raw, purpose, audience, authorization, target]
        right_outputs = [result, final, acknowledged, confirm, send, delivery, state]
        load.click(lambda current, name: form(controller.load_example(current, name), current),
                   [state, example], form_inputs + right_outputs, queue=False, **options)
        clear.click(lambda current: form(controller.clear(current), current),
                    state, form_inputs + right_outputs, queue=False, **options)
        check.click(run_check, [state, *form_inputs], [*right_outputs, check],
                    api_visibility="private", show_progress="minimal", show_progress_on=check)
        for component in (raw, purpose, audience, authorization):
            component.input(reset, state, right_outputs, queue=False, **options)
        edit_inputs = [state, final, target]
        final.input(user_edit, edit_inputs, right_outputs, queue=False, trigger_mode="always_last", **options)
        # Gradio also emits change for value updates. The controller compares the
        # incoming values with the confirmed snapshot before revoking a token.
        final.change(apply_edit, edit_inputs, right_outputs, queue=False, **options)
        target.change(user_edit, edit_inputs, right_outputs, queue=False, **options)
        acknowledged.input(withdraw, [state, acknowledged], right_outputs, queue=False, **options)
        confirm.click(confirm_text, [state, final, target, acknowledged], right_outputs, queue=False, **options)
        send.click(send_text, [state, final, target], right_outputs, **options)
    return demo


if __name__ == "__main__":
    build_demo().launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        show_error=False,
        ssr_mode=False,
    )
