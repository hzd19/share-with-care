"""V2 Feishu self-built app bot (long-connection P2P + Card JSON 2.0)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import os
import re
import ssl
from string import punctuation
from threading import Lock
import time
from typing import Any

from dotenv import load_dotenv
import lark_oapi as lark
from lark_oapi.api.im.v1 import (
    CreateMessageRequest,
    CreateMessageRequestBody,
    P2ImMessageReceiveV1,
    PatchMessageRequest,
    PatchMessageRequestBody,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)
from lark_oapi.event.callback.model.p2_card_action_trigger import (
    P2CardActionTrigger,
    P2CardActionTriggerResponse,
)
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
import requests

from core.audit_logger import AuditLogger
from core.confirmation import ConfirmationError, ConfirmationManager
from core.llm_client import OllamaPrivacyClient
from core.privacy_engine import PrivacyEngine
from core.schemas import (
    AudienceScope,
    AuditLogEntry,
    AuthorizationStatus,
    ChannelType,
    CheckRequest,
    CheckStatus,
    ConfirmRequest,
    SendRequest,
    SendResult,
    SendStatus,
    ShareContext,
)
from feishu.card_builder import (
    build_checking_card,
    build_clarification_card,
    build_error_card,
    build_receipt_card,
    build_result_card,
    build_sending_card,
)

logger = logging.getLogger(__name__)

_CANCEL_WORDS = frozenset({"取消", "取消检查", "cancel"})
_CHECK_CANCELLED_MESSAGE = "已取消本次隐私检查。"
_RAW_TEXT_FIELDS = ("原文", "正文", "内容")
_FIELD_PATTERN = re.compile(r"(目的|受众|授权|原文|正文|内容)\s*[:：]")
_PUBLIC_AUDIENCE_HINTS = ("公开群", "大群", "全员群", "跨组公开")
_STAFF_AUDIENCE_HINTS = ("工作人员群", "内部群", "核心群", "工作群")
_COURSE_AUDIENCE_HINTS = ("项目组", "课程组", "课题组")
_UNAUTHORIZED_HINTS = ("未授权", "未获授权", "没有授权", "没授权", "不同意")
_AUTHORIZED_HINTS = ("已授权", "已获授权", "授权了", "已同意", "本人同意")
_NO_THIRD_PARTY_HINTS = ("不涉及第三方", "无第三方", "不涉及他人")
_KEYWORD_ONLY_PATTERN = re.compile(
    r"(?:[\s" + re.escape(punctuation + "，。；、：！？（）【】《》“”‘’…—·") + r"]|"
    + "|".join(
        _PUBLIC_AUDIENCE_HINTS + _STAFF_AUDIENCE_HINTS + _COURSE_AUDIENCE_HINTS
        + _UNAUTHORIZED_HINTS + _AUTHORIZED_HINTS + _NO_THIRD_PARTY_HINTS
    ) + r")*"
)


class FeishuBotConfig(BaseModel):
    """V2 Feishu self-built app credentials and group chat allowlist."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    app_id: str = Field(..., min_length=1)
    app_secret: SecretStr
    group_chat_ids: dict[str, str] = Field(default_factory=dict)


def load_feishu_bot_config_from_env() -> FeishuBotConfig:
    """Load V2 bot config from environment; call only when starting V2 bot."""
    load_dotenv()
    app_id = (os.getenv("FEISHU_APP_ID") or "").strip()
    app_secret = (os.getenv("FEISHU_APP_SECRET") or "").strip()
    if not app_id or not app_secret:
        raise ValueError("请先在 .env 中配置 FEISHU_APP_ID 和 FEISHU_APP_SECRET。")

    group_chat_ids: dict[str, str] = {}
    for alias in ("staff", "public"):
        chat_id = (os.getenv(f"FEISHU_CHAT_ID_{alias.upper()}") or "").strip()
        if chat_id:
            group_chat_ids[alias] = chat_id

    return FeishuBotConfig(
        app_id=app_id,
        app_secret=SecretStr(app_secret),
        group_chat_ids=group_chat_ids,
    )


def _apply_keyword_hints(
    audience_text: str,
    authorization_text: str,
    ctx: dict[str, Any],
) -> None:
    if any(kw in audience_text for kw in _PUBLIC_AUDIENCE_HINTS):
        ctx["audience_scope"] = AudienceScope.PUBLIC_GROUP
        ctx["target_group_alias"] = "public"
        if not ctx["audience"]:
            ctx["audience"] = "公开群"
    elif any(kw in audience_text for kw in _STAFF_AUDIENCE_HINTS):
        ctx["audience_scope"] = AudienceScope.STAFF_INTERNAL
        ctx["target_group_alias"] = "staff"
        if not ctx["audience"]:
            ctx["audience"] = "工作人员群"
    elif any(kw in audience_text for kw in _COURSE_AUDIENCE_HINTS) and ctx["audience_scope"] is AudienceScope.CUSTOM:
        ctx["audience_scope"] = AudienceScope.COURSE_TEAM
        if not ctx["audience"]:
            ctx["audience"] = "项目组"

    if any(kw in authorization_text for kw in _UNAUTHORIZED_HINTS):
        ctx["authorization"] = AuthorizationStatus.UNAUTHORIZED
    elif any(kw in authorization_text for kw in _AUTHORIZED_HINTS):
        ctx["authorization"] = AuthorizationStatus.AUTHORIZED
    elif any(kw in authorization_text for kw in _NO_THIRD_PARTY_HINTS):
        ctx["authorization"] = AuthorizationStatus.NOT_APPLICABLE


def _parse_fields(text: str) -> tuple[dict[str, str], str]:
    field_lines: dict[str, list[str]] = {}
    remaining_lines: list[str] = []
    raw_key: str | None = None
    for line in text.splitlines():
        matches = list(_FIELD_PATTERN.finditer(line))
        prefix = line[: matches[0].start()].strip() if matches else line.strip()
        if raw_key is not None and (not matches or prefix):
            field_lines[raw_key].append(line)
            continue
        if prefix:
            remaining_lines.append(prefix)
        if not matches:
            continue
        ends = [match.start() for match in matches[1:]] + [len(line)]
        for match, end in zip(matches, ends):
            key = match.group(1)
            value = line[match.end() : end].strip()
            if key not in _RAW_TEXT_FIELDS or end < len(line):
                value = value.rstrip("，,；;")
            field_lines[key] = [value]
        raw_key = key if key in _RAW_TEXT_FIELDS else None
    fields = {key: "\n".join(lines).strip() for key, lines in field_lines.items()}
    return fields, "\n".join(remaining_lines).strip()


def parse_initial_message(text: str) -> tuple[str, ShareContext]:
    """Parse an initial P2P text into (raw_text, ShareContext)."""
    fields, remaining = _parse_fields(text)
    ctx_data: dict[str, Any] = {
        "purpose": fields.get("目的", ""),
        "audience": fields.get("受众", ""),
        "audience_scope": AudienceScope.CUSTOM,
        "target_group_alias": None,
        "authorization": AuthorizationStatus.UNKNOWN,
    }
    raw_text = fields.get("原文") or fields.get("正文") or fields.get("内容") or remaining or text.strip()
    _apply_keyword_hints(fields.get("受众", remaining), fields.get("授权", remaining), ctx_data)

    return raw_text, ShareContext(**ctx_data)


def merge_clarification_reply(reply_text: str, base: ShareContext) -> ShareContext:
    """Merge a user's clarification reply into the pending ShareContext."""
    fields, remaining = _parse_fields(reply_text)
    ctx_data: dict[str, Any] = {
        "purpose": fields.get("目的") or base.purpose,
        "audience": fields.get("受众") or base.audience,
        "audience_scope": base.audience_scope,
        "target_group_alias": base.target_group_alias,
        "authorization": base.authorization,
        "authorization_note": base.authorization_note,
    }
    _apply_keyword_hints(fields.get("受众", remaining), fields.get("授权", remaining), ctx_data)

    if not ctx_data["purpose"] and not _KEYWORD_ONLY_PATTERN.fullmatch(remaining):
        ctx_data["purpose"] = remaining

    return ShareContext(**ctx_data)


@dataclass
class _PendingClarification:
    raw_text: str
    context: ShareContext


@dataclass
class _DraftRecord:
    draft_id: str
    revised_text: str
    owner_open_id: str
    p2p_chat_id: str
    card_message_id: str
    check_status: CheckStatus
    audience_scope: AudienceScope
    risk_count: int
    state: str = "ready"  # "ready" | "sending" | "cancelled" | "done"


class LarkMessageAdapter:
    """Thin wrapper around lark_oapi IM v1 APIs (no auto-retry on group send)."""

    def __init__(self, lark_client: lark.Client) -> None:
        self._client = lark_client

    def reply_card(self, message_id: str, card: dict[str, Any]) -> str | None:
        request = (
            ReplyMessageRequest.builder()
            .message_id(message_id)
            .request_body(
                ReplyMessageRequestBody.builder()
                .msg_type("interactive")
                .content(json.dumps(card, ensure_ascii=False))
                .build()
            )
            .build()
        )
        try:
            response = self._client.im.v1.message.reply(request)
        except Exception:
            logger.warning("Failed to reply card: SDK request raised an exception.")
            return None
        if response.success() and response.data is not None:
            return response.data.message_id
        logger.warning("Failed to reply card: code=%s", getattr(response, "code", None))
        return None

    def patch_card(self, message_id: str, card: dict[str, Any]) -> bool:
        request = (
            PatchMessageRequest.builder()
            .message_id(message_id)
            .request_body(
                PatchMessageRequestBody.builder()
                .content(json.dumps(card, ensure_ascii=False))
                .build()
            )
            .build()
        )
        try:
            response = self._client.im.v1.message.patch(request)
        except Exception:
            logger.warning("Failed to patch card: SDK request raised an exception.")
            return False
        if not response.success():
            logger.warning("Failed to patch card: code=%s", getattr(response, "code", None))
            return False
        return True

    def send_group_text(self, chat_id: str, target_group_alias: str, text: str) -> SendResult:
        """Send plain text to a target group exactly once (never auto-retry)."""
        start = time.monotonic()
        request = (
            CreateMessageRequest.builder()
            .receive_id_type("chat_id")
            .request_body(
                CreateMessageRequestBody.builder()
                .receive_id(chat_id)
                .msg_type("text")
                .content(json.dumps({"text": text}, ensure_ascii=False))
                .build()
            )
            .build()
        )
        try:
            response = self._client.im.v1.message.create(request)
        except (TimeoutError, ConnectionError, OSError, requests.RequestException):
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return SendResult(
                status=SendStatus.UNKNOWN,
                target_group_alias=target_group_alias,
                channel=ChannelType.FEISHU_BOT,
                elapsed_ms=elapsed_ms,
                human_verification_required=True,
                message="发送请求超时或网络异常，结果未知。请前往目标群人工核对，系统不会自动重试。",
            )
        except Exception:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return SendResult(
                status=SendStatus.UNKNOWN,
                target_group_alias=target_group_alias,
                channel=ChannelType.FEISHU_BOT,
                elapsed_ms=elapsed_ms,
                human_verification_required=True,
                message="发送过程中发生未知异常，结果未知。请前往目标群人工核对，系统不会自动重试。",
            )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        raw_status = getattr(getattr(response, "raw", None), "status_code", None)
        if raw_status in (502, 503, 504):
            return SendResult(
                status=SendStatus.UNKNOWN,
                target_group_alias=target_group_alias,
                channel=ChannelType.FEISHU_BOT,
                elapsed_ms=elapsed_ms,
                human_verification_required=True,
                message="飞书网关超时或不可用，结果未知。请前往目标群人工核对，系统不会自动重试。",
            )

        if response.success():
            platform_msg_id = (
                response.data.message_id if getattr(response, "data", None) is not None else None
            )
            return SendResult(
                status=SendStatus.SENT,
                target_group_alias=target_group_alias,
                channel=ChannelType.FEISHU_BOT,
                platform_code=getattr(response, "code", 0),
                platform_message_id=platform_msg_id,
                elapsed_ms=elapsed_ms,
                human_verification_required=True,
                message="已发送至目标群，请前往群内人工核对最终消息。",
            )

        return SendResult(
            status=SendStatus.FAILED,
            target_group_alias=target_group_alias,
            channel=ChannelType.FEISHU_BOT,
            platform_code=getattr(response, "code", None),
            elapsed_ms=elapsed_ms,
            human_verification_required=False,
            message="飞书接口返回发送失败，请检查机器人是否已加入目标群及发送权限。",
        )


def _card_action_response(
    *,
    toast_type: str,
    toast_content: str,
    card: dict[str, Any] | None = None,
) -> P2CardActionTriggerResponse:
    payload: dict[str, Any] = {
        "toast": {
            "type": toast_type,
            "content": toast_content,
        }
    }
    if card is not None:
        payload["card"] = {
            "type": "raw",
            "data": card,
        }
    return P2CardActionTriggerResponse(payload)


class FeishuBotService:
    """In-memory orchestrator for V2 P2P privacy checks and card confirmations."""

    def __init__(
        self,
        privacy_engine: PrivacyEngine,
        confirmation_manager: ConfirmationManager,
        audit_logger: AuditLogger,
        messenger: LarkMessageAdapter,
        group_chat_ids: Mapping[str, str],
        submit_task: Callable[..., Future[Any] | None] | None = None,
    ) -> None:
        self._engine = privacy_engine
        self._confirmation_manager = confirmation_manager
        self._audit_logger = audit_logger
        self._messenger = messenger
        self._group_chat_ids = {
            alias: chat_id.strip()
            for alias, chat_id in group_chat_ids.items()
            if alias in ("staff", "public") and chat_id and chat_id.strip()
        }
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=4, thread_name_prefix="feishu-bot")
            if submit_task is None
            else None
        )
        self._submit_task = submit_task if submit_task is not None else self._executor.submit
        self._lock = Lock()
        self._seen_message_ids: set[str] = set()
        self._generations: dict[tuple[str, str], int] = {}
        self._pending: dict[tuple[str, str], _PendingClarification] = {}
        self._drafts: dict[str, _DraftRecord] = {}
        self._card_to_draft: dict[str, str] = {}

    def shutdown(self, wait: bool = True) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=wait)

    def _safe_audit_log(self, entry: AuditLogEntry) -> None:
        try:
            self._audit_logger.log(entry)
        except Exception:
            logger.warning("Audit log write failed; continuing without interrupting bot flow.")

    def on_message_receive(self, data: P2ImMessageReceiveV1) -> None:
        """Handle im.message.receive_v1 (p2p text only); returns None immediately (<3s)."""
        event = getattr(data, "event", None)
        message = getattr(event, "message", None)
        sender = getattr(event, "sender", None)
        sender_id = getattr(sender, "sender_id", None)
        if message is None or sender_id is None:
            return None

        if getattr(message, "chat_type", None) != "p2p":
            return None
        if getattr(message, "message_type", None) != "text":
            return None

        message_id = (getattr(message, "message_id", None) or "").strip()
        chat_id = (getattr(message, "chat_id", None) or "").strip()
        open_id = (getattr(sender_id, "open_id", None) or "").strip()
        if not message_id or not chat_id or not open_id:
            return None

        try:
            content_obj = json.loads(getattr(message, "content", "") or "{}")
            text = str(content_obj.get("text") or "").strip()
        except (ValueError, TypeError):
            return None
        if not text:
            return None

        session_key = (open_id, chat_id)
        cancelled = text.lower() in _CANCEL_WORDS
        with self._lock:
            if message_id in self._seen_message_ids:
                return None
            self._seen_message_ids.add(message_id)
            # Order checks by message acceptance even if workers start out of order.
            gen = self._generations.get(session_key, 0) + 1
            self._generations[session_key] = gen
            if cancelled:
                self._pending.pop(session_key, None)
                cancelled_card_ids: list[str] = []
                for draft in self._drafts.values():
                    if draft.state == "ready" and (draft.owner_open_id, draft.p2p_chat_id) == session_key:
                        self._cancel_draft(draft)
                        cancelled_card_ids.append(draft.card_message_id)
            pending = None if cancelled else self._pending.get(session_key)

        if cancelled:
            self._submit_task(self._reply_to_check_cancellation, message_id, cancelled_card_ids)
        else:
            self._submit_task(self._process_p2p_text, message_id, session_key, text, gen, pending)
        return None

    def _cancel_draft(self, draft: _DraftRecord) -> None:
        """Cancel a ready draft while holding the service lock."""
        draft.state = "cancelled"
        self._confirmation_manager.invalidate_draft(draft.draft_id, reason="用户已取消发送。")

    def _reply_to_check_cancellation(self, message_id: str, card_message_ids: list[str]) -> None:
        receipt = build_receipt_card("CANCELLED", _CHECK_CANCELLED_MESSAGE)
        self._messenger.reply_card(message_id, receipt)
        for card_message_id in card_message_ids:
            self._messenger.patch_card(card_message_id, receipt)

    def _process_p2p_text(
        self,
        message_id: str,
        session_key: tuple[str, str],
        text: str,
        gen: int,
        pending: _PendingClarification | None,
    ) -> None:
        card_message_id = self._messenger.reply_card(message_id, build_checking_card())
        if not card_message_id:
            return

        fields, _ = _parse_fields(text)
        has_explicit_raw_text = any(fields.get(key) for key in _RAW_TEXT_FIELDS)

        if pending is not None and not has_explicit_raw_text:
            raw_text = pending.raw_text
            context = merge_clarification_reply(text, pending.context)
        else:
            raw_text, context = parse_initial_message(text)

        resolved_scope = context.audience_scope
        request = CheckRequest(
            raw_text=raw_text,
            context=context,
            channel=ChannelType.FEISHU_BOT,
        )

        start = time.monotonic()
        try:
            response = self._engine.check(request)
        except Exception:
            logger.exception("Unexpected error during PrivacyEngine.check")
            self._messenger.patch_card(
                card_message_id,
                build_error_card("本地隐私检查发生未知异常，已安全停止，请稍后重试。"),
            )
            return
        elapsed_ms = int((time.monotonic() - start) * 1000)

        self._safe_audit_log(
            AuditLogEntry(
                channel=ChannelType.FEISHU_BOT,
                audience_scope=resolved_scope,
                check_status=response.status,
                risk_count=len(response.risks),
                elapsed_ms=elapsed_ms,
                metadata={
                    "event": "check",
                    "review_passed": (
                        response.review.passed if response.review is not None else None
                    ),
                },
            )
        )

        revised_text = (response.revised_text or "").strip()
        record = None
        needs_clarification = response.status is CheckStatus.NEEDS_CLARIFICATION
        if needs_clarification:
            result_card = build_clarification_card(response.clarification_questions)
        else:
            result_card = build_result_card(
                response,
                allowed_group_aliases=list(self._group_chat_ids.keys()),
                default_group_alias=context.target_group_alias,
            )
            if response.review and response.review.passed and revised_text:
                open_id, chat_id = session_key
                record = _DraftRecord(
                    draft_id=response.draft_id,
                    revised_text=revised_text,
                    owner_open_id=open_id,
                    p2p_chat_id=chat_id,
                    card_message_id=card_message_id,
                    check_status=response.status,
                    audience_scope=resolved_scope,
                    risk_count=len(response.risks),
                )

        with self._lock:
            stale = self._generations[session_key] != gen
            if not stale:
                if needs_clarification:
                    self._pending[session_key] = _PendingClarification(raw_text, context)
                else:
                    self._pending.pop(session_key, None)
                    if record is not None:
                        self._confirmation_manager.register_draft(response, checked_scope=resolved_scope)
                        self._drafts[record.draft_id] = record
                        self._card_to_draft[card_message_id] = record.draft_id

        if stale:
            result_card = build_receipt_card("CANCELLED", _CHECK_CANCELLED_MESSAGE)
        self._messenger.patch_card(card_message_id, result_card)

    def on_card_action(self, data: P2CardActionTrigger) -> P2CardActionTriggerResponse:
        """Handle card.action.trigger synchronously within 3 seconds."""
        event = getattr(data, "event", None)
        context = getattr(event, "context", None)
        operator = getattr(event, "operator", None)
        action_obj = getattr(event, "action", None)

        open_message_id = (getattr(context, "open_message_id", None) or "").strip()
        operator_open_id = (getattr(operator, "open_id", None) or "").strip()
        action_value = getattr(action_obj, "value", None) or {}
        form_value = getattr(action_obj, "form_value", None) or {}

        if not isinstance(action_value, dict):
            action_value = {}
        if not isinstance(form_value, dict):
            form_value = {}

        action_name = str(action_value.get("action") or "").strip()
        if not action_name:
            button_name = str(getattr(action_obj, "name", None) or "").strip()
            action_name = {
                "confirm_send_btn": "confirm_send",
                "cancel_btn": "cancel",
            }.get(button_name, "")
        target_alias = str(form_value.get("target_group_alias") or "").strip()

        draft_to_send: _DraftRecord | None = None
        target_chat_id: str | None = None
        rejected_audit: AuditLogEntry | None = None

        with self._lock:
            draft_id = self._card_to_draft.get(open_message_id)
            draft = self._drafts.get(draft_id) if draft_id else None
            if draft is None:
                return _card_action_response(
                    toast_type="error",
                    toast_content="未找到对应的检查草稿或已过期，请重新发起检查。",
                )

            if operator_open_id != draft.owner_open_id:
                return _card_action_response(
                    toast_type="error",
                    toast_content="仅原始发起人可操作该确认卡片。",
                )

            if action_name == "cancel":
                if draft.state != "ready":
                    return _card_action_response(
                        toast_type="warning",
                        toast_content="当前草稿已处理，无法重复取消。",
                    )
                self._cancel_draft(draft)
                return _card_action_response(
                    toast_type="info",
                    toast_content="已取消发送。",
                    card=build_receipt_card("CANCELLED", "已取消本次发送。"),
                )

            if action_name != "confirm_send":
                return _card_action_response(
                    toast_type="error",
                    toast_content="不支持的卡片操作。",
                )

            if draft.state != "ready":
                reason = (
                    "该草稿已取消，请重新发起检查。"
                    if draft.state == "cancelled"
                    else "该草稿正在发送或已完成，请勿重复点击。"
                )
                rejected_audit = AuditLogEntry(
                    channel=ChannelType.FEISHU_BOT,
                    audience_scope=draft.audience_scope,
                    target_group_alias=target_alias or None,
                    check_status=draft.check_status,
                    risk_count=draft.risk_count,
                    send_status=SendStatus.REJECTED,
                    is_duplicate_blocked=True,
                    metadata={"event": "duplicate_blocked"},
                )
                response_err = _card_action_response(
                    toast_type="error",
                    toast_content=reason,
                )
            elif target_alias not in self._group_chat_ids:
                rejected_audit = AuditLogEntry(
                    channel=ChannelType.FEISHU_BOT,
                    audience_scope=draft.audience_scope,
                    target_group_alias=None,
                    check_status=draft.check_status,
                    risk_count=draft.risk_count,
                    send_status=SendStatus.REJECTED,
                    metadata={"event": "send"},
                )
                response_err = _card_action_response(
                    toast_type="error",
                    toast_content="目标群未在白名单中配置，已拦截发送。",
                )
            else:
                try:
                    confirm_req = ConfirmRequest(
                        draft_id=draft.draft_id,
                        final_text=draft.revised_text,
                        target_group_alias=target_alias,
                        user_acknowledged=True,
                    )
                    token = self._confirmation_manager.confirm(confirm_req)
                    send_req = SendRequest(
                        token_id=token.token_id,
                        final_text=draft.revised_text,
                        target_group_alias=target_alias,
                        channel=ChannelType.FEISHU_BOT,
                    )
                    self._confirmation_manager.consume_for_send(send_req)
                except (ConfirmationError, ValidationError) as err:
                    rejected_audit = AuditLogEntry(
                        channel=ChannelType.FEISHU_BOT,
                        audience_scope=draft.audience_scope,
                        target_group_alias=target_alias,
                        check_status=draft.check_status,
                        risk_count=draft.risk_count,
                        send_status=SendStatus.REJECTED,
                        metadata={"event": "send"},
                    )
                    response_err = _card_action_response(
                        toast_type="error",
                        toast_content=str(err),
                    )
                else:
                    draft.state = "sending"
                    draft_to_send = draft
                    target_chat_id = self._group_chat_ids[target_alias]
                    response_err = None

        if rejected_audit is not None:
            self._safe_audit_log(rejected_audit)
        if response_err is not None:
            return response_err

        assert draft_to_send is not None and target_chat_id is not None
        self._submit_task(
            self._deliver_to_group,
            draft_to_send,
            target_alias,
            target_chat_id,
        )
        return _card_action_response(
            toast_type="info",
            toast_content="正在发送至目标群…",
        )

    def _deliver_to_group(
        self,
        draft: _DraftRecord,
        target_alias: str,
        target_chat_id: str,
    ) -> None:
        self._messenger.patch_card(draft.card_message_id, build_sending_card(target_alias))
        result = self._messenger.send_group_text(
            chat_id=target_chat_id,
            target_group_alias=target_alias,
            text=draft.revised_text,
        )
        with self._lock:
            draft.state = "done"

        receipt_card = build_receipt_card(
            status=result.status,
            message=result.message,
            target_group_alias=target_alias,
            platform_message_id=result.platform_message_id,
        )
        self._safe_audit_log(
            AuditLogEntry(
                channel=ChannelType.FEISHU_BOT,
                audience_scope=draft.audience_scope,
                target_group_alias=target_alias,
                check_status=draft.check_status,
                risk_count=draft.risk_count,
                send_status=result.status,
                elapsed_ms=result.elapsed_ms,
                metadata={"event": "send"},
            )
        )
        self._messenger.patch_card(draft.card_message_id, receipt_card)


def _ensure_ssl_cert_file() -> None:
    """Ensure Python SSL has a CA bundle (fixes macOS python.org missing cert.pem)."""
    if os.getenv("SSL_CERT_FILE") or ssl.get_default_verify_paths().cafile:
        return
    try:
        import certifi
    except ImportError:
        return
    cafile = certifi.where()
    if cafile and os.path.exists(cafile):
        os.environ["SSL_CERT_FILE"] = cafile


def build_ws_client(
    config: FeishuBotConfig,
    service: FeishuBotService,
) -> lark.ws.Client:
    """Create the Feishu SDK long-connection client with warning-level logging."""
    _ensure_ssl_cert_file()
    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(service.on_message_receive)
        .register_p2_card_action_trigger(service.on_card_action)
        .build()
    )
    return lark.ws.Client(
        config.app_id,
        config.app_secret.get_secret_value(),
        event_handler=event_handler,
        log_level=lark.LogLevel.WARNING,
    )


def main() -> None:
    """Entry point: python -m feishu.bot_client."""
    _ensure_ssl_cert_file()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_feishu_bot_config_from_env()
    lark_client = (
        lark.Client.builder()
        .app_id(config.app_id)
        .app_secret(config.app_secret.get_secret_value())
        .timeout(10)
        .log_level(lark.LogLevel.INFO)
        .build()
    )
    engine = PrivacyEngine(OllamaPrivacyClient())
    confirmation_manager = ConfirmationManager(config.group_chat_ids.keys())
    audit_logger = AuditLogger()
    messenger = LarkMessageAdapter(lark_client)
    service = FeishuBotService(
        privacy_engine=engine,
        confirmation_manager=confirmation_manager,
        audit_logger=audit_logger,
        messenger=messenger,
        group_chat_ids=config.group_chat_ids,
    )
    ws_client = build_ws_client(config, service)
    logger.info(
        "Share with Care V2 Feishu bot started (configured groups: %s)",
        sorted(config.group_chat_ids.keys()),
    )
    try:
        ws_client.start()
    finally:
        service.shutdown(wait=False)


if __name__ == "__main__":
    main()
