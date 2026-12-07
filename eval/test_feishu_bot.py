"""Offline mock tests for V2 Feishu self-built app bot (zero real network calls)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import lark_oapi as lark
import pytest
import requests

from core.audit_logger import AuditLogger
from core.confirmation import ConfirmationManager
from core.privacy_engine import PrivacyEngine
from core.schemas import (
    ActionDecision,
    AudienceScope,
    CheckRequest,
    CheckResponse,
    CheckStatus,
    ReviewReport,
    RiskCategory,
    RiskItem,
    RiskSeverity,
    SendStatus,
)
from feishu.bot_client import (
    FeishuBotConfig,
    FeishuBotService,
    LarkMessageAdapter,
    build_ws_client,
)
from feishu.card_builder import DATA_BOUNDARY_NOTE, build_result_card

RAW_SENSITIVE = "小林因抑郁症治疗，本周无法参加，电话 13812345678。任务由小周接手。"
REVISED_SAFE = "小林本周无法参加，任务由小周接手。"
APP_SECRET_VALUE = "super-secret-feishu-app-key"
STAFF_CHAT_ID = "oc_staff_group_001"
PUBLIC_CHAT_ID = "oc_public_group_002"
OWNER_OPEN_ID = "ou_owner_001"
ATTACKER_OPEN_ID = "ou_attacker_999"
P2P_CHAT_ID = "oc_p2p_001"


class _FakeLLMClient:
    """Deterministic local LLM stub (no Ollama/network needed)."""

    def __init__(self, revised_text: str = REVISED_SAFE) -> None:
        self.revised_text = revised_text
        self.calls: list[CheckRequest] = []

    def analyze(
        self, request: CheckRequest, rule_risks: list[RiskItem]
    ) -> dict[str, Any]:
        self.calls.append(request)
        return {
            "risks": [
                {
                    "span_text": "抑郁症治疗",
                    "category": RiskCategory.SENSITIVE_ATTRIBUTE.value,
                    "severity": RiskSeverity.HIGH.value,
                    "recommended_action": ActionDecision.OMIT.value,
                    "reason": "健康状况与任务交接无关",
                },
                {
                    "span_text": "13812345678",
                    "category": RiskCategory.DIRECT_IDENTIFIER.value,
                    "severity": RiskSeverity.MEDIUM.value,
                    "recommended_action": ActionDecision.OMIT.value,
                    "reason": "未确认手机号共享授权",
                },
            ],
            "revised_text": self.revised_text,
            "kept_summary": ["人员安排", "本周时间"],
            "omitted_summary": ["具体病因", "联系电话"],
        }


def _make_sdk_response(
    *,
    success: bool = True,
    code: int = 0,
    message_id: str | None = None,
    raw_status: int = 200,
) -> SimpleNamespace:
    return SimpleNamespace(
        success=lambda: success,
        code=code,
        data=SimpleNamespace(message_id=message_id) if message_id is not None else None,
        raw=SimpleNamespace(status_code=raw_status),
    )


def _make_fake_lark_client(
    *,
    create_side_effect: Any = None,
    create_response: Any = None,
) -> SimpleNamespace:
    reply_counter = {"n": 0}

    def _reply(req: Any) -> SimpleNamespace:
        reply_counter["n"] += 1
        return _make_sdk_response(
            success=True,
            code=0,
            message_id=f"om_card_{reply_counter['n']}",
        )

    reply_mock = Mock(side_effect=_reply)
    patch_mock = Mock(return_value=_make_sdk_response(success=True, code=0))
    if create_side_effect is not None:
        create_mock = Mock(side_effect=create_side_effect)
    else:
        create_mock = Mock(
            return_value=create_response
            or _make_sdk_response(success=True, code=0, message_id="om_group_sent_001")
        )
    return SimpleNamespace(
        im=SimpleNamespace(
            v1=SimpleNamespace(
                message=SimpleNamespace(
                    reply=reply_mock,
                    patch=patch_mock,
                    create=create_mock,
                )
            )
        )
    )


def _make_p2p_event(
    *,
    message_id: str,
    text: str,
    open_id: str = OWNER_OPEN_ID,
    chat_id: str = P2P_CHAT_ID,
    chat_type: str = "p2p",
    message_type: str = "text",
) -> SimpleNamespace:
    return SimpleNamespace(
        event=SimpleNamespace(
            message=SimpleNamespace(
                message_id=message_id,
                chat_id=chat_id,
                chat_type=chat_type,
                message_type=message_type,
                content=json.dumps({"text": text}, ensure_ascii=False),
            ),
            sender=SimpleNamespace(
                sender_id=SimpleNamespace(open_id=open_id),
            ),
        )
    )


def _make_card_action_event(
    *,
    open_message_id: str,
    action: str,
    operator_open_id: str = OWNER_OPEN_ID,
    target_group_alias: str | None = None,
    draft_id: str = "ignored",
) -> SimpleNamespace:
    form_value = (
        {"target_group_alias": target_group_alias}
        if target_group_alias is not None
        else {}
    )
    return SimpleNamespace(
        event=SimpleNamespace(
            context=SimpleNamespace(open_message_id=open_message_id),
            operator=SimpleNamespace(open_id=operator_open_id),
            action=SimpleNamespace(
                value={"action": action, "draft_id": draft_id},
                form_value=form_value,
            ),
        )
    )


def _build_service(
    tmp_path: Path,
    *,
    llm_client: Any = None,
    fake_lark: Any = None,
    group_chat_ids: dict[str, str] | None = None,
    sync_exec: bool = True,
) -> tuple[FeishuBotService, Any, Path]:
    if llm_client is None:
        llm_client = _FakeLLMClient()
    if fake_lark is None:
        fake_lark = _make_fake_lark_client()
    if group_chat_ids is None:
        group_chat_ids = {"staff": STAFF_CHAT_ID, "public": PUBLIC_CHAT_ID}
    audit_path = tmp_path / "audit.jsonl"
    engine = PrivacyEngine(llm_client)
    confirmation_manager = ConfirmationManager(group_chat_ids.keys())
    audit_logger = AuditLogger(audit_path)
    messenger = LarkMessageAdapter(fake_lark)

    submit = (lambda fn, *args, **kwargs: fn(*args, **kwargs)) if sync_exec else None
    service = FeishuBotService(
        privacy_engine=engine,
        confirmation_manager=confirmation_manager,
        audit_logger=audit_logger,
        messenger=messenger,
        group_chat_ids=group_chat_ids,
        submit_task=submit,
    )
    return service, fake_lark, audit_path


def _extract_card_from_call(call_args: Any) -> dict[str, Any]:
    req = call_args.args[0]
    return json.loads(req.request_body.content)


def test_message_id_deduplication_and_p2p_filter(tmp_path: Path) -> None:
    llm = _FakeLLMClient()
    service, fake_lark, _ = _build_service(tmp_path, llm_client=llm)

    event = _make_p2p_event(
        message_id="om_dup_1",
        text=f"原文：{RAW_SENSITIVE}\n目的：同步任务交接\n受众：公开群\n授权：未授权",
    )
    assert service.on_message_receive(event) is None
    assert service.on_message_receive(event) is None  # duplicate ignored

    # Non-p2p group message ignored
    group_event = _make_p2p_event(
        message_id="om_group_1",
        text="群里消息",
        chat_type="group",
    )
    assert service.on_message_receive(group_event) is None

    assert fake_lark.im.v1.message.reply.call_count == 1
    assert fake_lark.im.v1.message.patch.call_count == 1
    assert len(llm.calls) == 1


def test_p2p_placeholder_then_async_result_card_structure(tmp_path: Path) -> None:
    service, fake_lark, _ = _build_service(tmp_path, sync_exec=False)
    try:
        event = _make_p2p_event(
            message_id="om_async_1",
            text=f"原文：{RAW_SENSITIVE}\n目的：同步任务交接\n受众：公开群\n授权：未授权",
        )
        assert service.on_message_receive(event) is None
    finally:
        service.shutdown(wait=True)

    assert fake_lark.im.v1.message.reply.call_count == 1
    placeholder_card = _extract_card_from_call(fake_lark.im.v1.message.reply.call_args)
    assert placeholder_card["schema"] == "2.0"
    assert placeholder_card["config"] == {"update_multi": True, "enable_forward": False}
    assert "正在本机 Ollama 分析隐私风险" in json.dumps(placeholder_card, ensure_ascii=False)

    assert fake_lark.im.v1.message.patch.call_count == 1
    result_card = _extract_card_from_call(fake_lark.im.v1.message.patch.call_args)
    assert result_card["schema"] == "2.0"
    assert result_card["config"] == {"update_multi": True, "enable_forward": False}

    elements = result_card["body"]["elements"]
    markdown_contents = [
        el["content"] for el in elements if el.get("tag") == "markdown"
    ]
    assert any("color='red'" in c for c in markdown_contents)
    assert any("color='orange'" in c for c in markdown_contents)

    plain_texts = [
        el["text"]["content"]
        for el in elements
        if el.get("tag") == "div" and el.get("text", {}).get("tag") == "plain_text"
    ]
    assert REVISED_SAFE in plain_texts
    assert any("人员安排" in t for t in plain_texts)
    assert DATA_BOUNDARY_NOTE in plain_texts

    forms = [el for el in elements if el.get("tag") == "form"]
    assert len(forms) == 1
    form_elements = forms[0]["elements"]
    select = next(el for el in form_elements if el.get("tag") == "select_static")
    assert select["name"] == "target_group_alias"
    assert select["required"] is True
    assert {opt["value"] for opt in select["options"]} == {"staff", "public"}

    submit_btn = next(el for el in form_elements if el.get("tag") == "button")
    assert submit_btn["form_action_type"] == "submit"
    assert submit_btn["text"]["content"] == "确认并发送"
    assert submit_btn["behaviors"][0]["type"] == "callback"
    assert submit_btn["behaviors"][0]["value"]["action"] == "confirm_send"

    outer_buttons = [el for el in elements if el.get("tag") == "button"]
    assert len(outer_buttons) == 1
    assert outer_buttons[0]["text"]["content"] == "取消"
    assert outer_buttons[0]["behaviors"][0]["type"] == "callback"
    assert all(el.get("text", {}).get("content") != "取消" for el in form_elements)


def test_two_round_clarification_and_cancel_clear(tmp_path: Path) -> None:
    llm = _FakeLLMClient()
    service, fake_lark, _ = _build_service(tmp_path, llm_client=llm)

    service.on_message_receive(_make_p2p_event(message_id="om_c1", text=RAW_SENSITIVE))
    assert len(llm.calls) == 0
    card_1 = _extract_card_from_call(fake_lark.im.v1.message.patch.call_args)
    assert "需要补充分享情境" in card_1["header"]["title"]["content"]
    assert all(el.get("tag") != "form" for el in card_1["body"]["elements"])

    service.on_message_receive(
        _make_p2p_event(
            message_id="om_c2",
            text="目的：跨组任务交接\n受众：公开群\n授权：未授权",
        )
    )
    assert len(llm.calls) == 1
    req = llm.calls[0]
    assert req.raw_text == RAW_SENSITIVE
    assert req.context.purpose == "跨组任务交接"
    assert req.context.audience_scope is AudienceScope.PUBLIC_GROUP
    card_2 = _extract_card_from_call(fake_lark.im.v1.message.patch.call_args)
    assert any(el.get("tag") == "form" for el in card_2["body"]["elements"])

    service.on_message_receive(_make_p2p_event(message_id="om_c3", text="另一条待检查消息"))
    service.on_message_receive(
        _make_p2p_event(
            message_id="om_c3_new",
            text="目的：说明任务交接\n受众：公开群\n授权：未授权\n原文：全新的待检查内容",
        )
    )
    assert len(llm.calls) == 2
    assert llm.calls[1].raw_text == "全新的待检查内容"

    service.on_message_receive(_make_p2p_event(message_id="om_c3_pending", text="再一条待检查消息"))
    service.on_message_receive(_make_p2p_event(message_id="om_c4", text="取消"))
    cancel_card = _extract_card_from_call(fake_lark.im.v1.message.reply.call_args)
    assert "已取消" in cancel_card["header"]["title"]["content"]


def test_form_confirm_sends_plain_text_and_writes_redacted_audit(tmp_path: Path) -> None:
    service, fake_lark, audit_path = _build_service(tmp_path)

    service.on_message_receive(
        _make_p2p_event(
            message_id="om_send_1",
            text=f"原文：{RAW_SENSITIVE}\n目的：任务交接\n受众：公开群\n授权：未授权",
        )
    )
    resp = service.on_card_action(
        _make_card_action_event(
            open_message_id="om_card_1",
            action="confirm_send",
            target_group_alias="public",
        )
    )
    assert resp.card is not None
    assert "正在发送" in resp.card.data["header"]["title"]["content"]

    assert fake_lark.im.v1.message.create.call_count == 1
    create_req = fake_lark.im.v1.message.create.call_args.args[0]
    assert create_req.receive_id_type == "chat_id"
    assert create_req.request_body.receive_id == PUBLIC_CHAT_ID
    assert create_req.request_body.msg_type == "text"
    assert json.loads(create_req.request_body.content) == {"text": REVISED_SAFE}

    receipt_card = _extract_card_from_call(fake_lark.im.v1.message.patch.call_args)
    assert "SENT" in receipt_card["header"]["title"]["content"]
    assert "om_group_sent_001" in json.dumps(receipt_card, ensure_ascii=False)
    assert all(el.get("tag") != "form" for el in receipt_card["body"]["elements"])

    audit_text = audit_path.read_text(encoding="utf-8")
    assert RAW_SENSITIVE not in audit_text
    assert REVISED_SAFE not in audit_text
    assert "13812345678" not in audit_text
    assert "抑郁症" not in audit_text
    assert APP_SECRET_VALUE not in audit_text
    assert '"send_status":"sent"' in audit_text


def test_impersonation_and_disallowed_target_are_blocked(tmp_path: Path) -> None:
    service, fake_lark, _ = _build_service(
        tmp_path,
        group_chat_ids={"staff": STAFF_CHAT_ID},
    )
    service.on_message_receive(
        _make_p2p_event(
            message_id="om_sec_1",
            text=f"原文：{RAW_SENSITIVE}\n目的：内部核对\n受众：工作人员群\n授权：未授权",
        )
    )

    imp_resp = service.on_card_action(
        _make_card_action_event(
            open_message_id="om_card_1",
            action="confirm_send",
            operator_open_id=ATTACKER_OPEN_ID,
            target_group_alias="staff",
        )
    )
    assert imp_resp.toast.type == "error"
    assert "原始发起人" in imp_resp.toast.content
    assert fake_lark.im.v1.message.create.call_count == 0

    for bad_target in ("public", "oc_evil_chat_999", "https://open.feishu.cn/hook"):
        bad_resp = service.on_card_action(
            _make_card_action_event(
                open_message_id="om_card_1",
                action="confirm_send",
                target_group_alias=bad_target,
            )
        )
        assert bad_resp.toast.type == "error"
    assert fake_lark.im.v1.message.create.call_count == 0


def test_review_failed_renders_no_form_and_cannot_send(tmp_path: Path) -> None:
    llm = _FakeLLMClient(revised_text="小林本周无法参加，电话 13812345678。")
    service, fake_lark, _ = _build_service(tmp_path, llm_client=llm)

    service.on_message_receive(
        _make_p2p_event(
            message_id="om_rf_1",
            text=f"原文：{RAW_SENSITIVE}\n目的：任务交接\n受众：公开群\n授权：未授权",
        )
    )
    card = _extract_card_from_call(fake_lark.im.v1.message.patch.call_args)
    assert "复查未通过" in card["header"]["title"]["content"]
    assert all(el.get("tag") != "form" for el in card["body"]["elements"])

    resp = service.on_card_action(
        _make_card_action_event(
            open_message_id="om_card_1",
            action="confirm_send",
            target_group_alias="public",
        )
    )
    assert resp.toast.type == "error"
    assert fake_lark.im.v1.message.create.call_count == 0

    no_review_card = build_result_card(
        CheckResponse(
            status=CheckStatus.PASS_READY,
            revised_text=REVISED_SAFE,
            review=None,
        ),
        allowed_group_aliases=["staff", "public"],
    )
    assert all(el.get("tag") != "form" for el in no_review_card["body"]["elements"])

    empty_text_card = build_result_card(
        CheckResponse(
            status=CheckStatus.PASS_READY,
            revised_text="   ",
            review=ReviewReport(passed=True),
        ),
        allowed_group_aliases=["staff", "public"],
    )
    assert all(el.get("tag") != "form" for el in empty_text_card["body"]["elements"])


def test_staff_scope_escalation_to_public_is_blocked(tmp_path: Path) -> None:
    service, fake_lark, _ = _build_service(tmp_path)
    service.on_message_receive(
        _make_p2p_event(
            message_id="om_esc_1",
            text=f"原文：{RAW_SENSITIVE}\n目的：内部核对\n受众：工作人员群\n授权：未授权",
        )
    )

    esc_resp = service.on_card_action(
        _make_card_action_event(
            open_message_id="om_card_1",
            action="confirm_send",
            target_group_alias="public",
        )
    )
    assert esc_resp.toast.type == "error"
    assert "公开群" in esc_resp.toast.content
    assert fake_lark.im.v1.message.create.call_count == 0

    ok_resp = service.on_card_action(
        _make_card_action_event(
            open_message_id="om_card_1",
            action="confirm_send",
            target_group_alias="staff",
        )
    )
    assert ok_resp.toast.type == "info"
    assert fake_lark.im.v1.message.create.call_count == 1


def test_concurrent_double_click_sends_only_once(tmp_path: Path) -> None:
    service, fake_lark, audit_path = _build_service(tmp_path, sync_exec=False)
    try:
        service.on_message_receive(
            _make_p2p_event(
                message_id="om_dbl_1",
                text=f"原文：{RAW_SENSITIVE}\n目的：任务交接\n受众：公开群\n授权：未授权",
            )
        )
        for _ in range(200):
            if fake_lark.im.v1.message.patch.call_count >= 1:
                break
            threading.Event().wait(0.01)

        barrier = threading.Barrier(2)

        def _click() -> Any:
            barrier.wait()
            return service.on_card_action(
                _make_card_action_event(
                    open_message_id="om_card_1",
                    action="confirm_send",
                    target_group_alias="public",
                )
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            res1, res2 = list(pool.map(lambda _: _click(), range(2)))
    finally:
        service.shutdown(wait=True)

    toast_types = sorted([res1.toast.type, res2.toast.type])
    assert toast_types == ["error", "info"]
    assert fake_lark.im.v1.message.create.call_count == 1
    audit_text = audit_path.read_text(encoding="utf-8")
    assert '"is_duplicate_blocked":true' in audit_text


def test_cancel_then_confirm_is_rejected(tmp_path: Path) -> None:
    service, fake_lark, _ = _build_service(tmp_path)
    service.on_message_receive(
        _make_p2p_event(
            message_id="om_can_1",
            text=f"原文：{RAW_SENSITIVE}\n目的：任务交接\n受众：公开群\n授权：未授权",
        )
    )

    cancel_resp = service.on_card_action(
        _make_card_action_event(open_message_id="om_card_1", action="cancel")
    )
    assert cancel_resp.card is not None
    assert "已取消" in cancel_resp.card.data["header"]["title"]["content"]

    confirm_resp = service.on_card_action(
        _make_card_action_event(
            open_message_id="om_card_1",
            action="confirm_send",
            target_group_alias="public",
        )
    )
    assert confirm_resp.toast.type == "error"
    assert "已取消" in confirm_resp.toast.content
    assert fake_lark.im.v1.message.create.call_count == 0


@pytest.mark.parametrize(
    "exc",
    [requests.Timeout("read timed out"), ConnectionError("network reset")],
)
def test_timeout_marks_unknown_with_zero_retry(tmp_path: Path, exc: Exception) -> None:
    fake_lark = _make_fake_lark_client(create_side_effect=exc)
    service, _, audit_path = _build_service(tmp_path, fake_lark=fake_lark)

    service.on_message_receive(
        _make_p2p_event(
            message_id="om_to_1",
            text=f"原文：{RAW_SENSITIVE}\n目的：任务交接\n受众：公开群\n授权：未授权",
        )
    )
    service.on_card_action(
        _make_card_action_event(
            open_message_id="om_card_1",
            action="confirm_send",
            target_group_alias="public",
        )
    )

    assert fake_lark.im.v1.message.create.call_count == 1
    receipt_card = _extract_card_from_call(fake_lark.im.v1.message.patch.call_args)
    assert "UNKNOWN" in receipt_card["header"]["title"]["content"]
    assert '"send_status":"unknown"' in audit_path.read_text(encoding="utf-8")


def test_v1_imports_cleanly_without_v2_env_and_secret_hygiene(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for var in (
        "FEISHU_APP_ID",
        "FEISHU_APP_SECRET",
        "FEISHU_CHAT_ID_STAFF",
        "FEISHU_CHAT_ID_PUBLIC",
    ):
        monkeypatch.delenv(var, raising=False)

    feishu_pkg = importlib.import_module("feishu")
    importlib.reload(feishu_pkg)
    assert hasattr(feishu_pkg, "FeishuWebhookSender")
    assert hasattr(feishu_pkg, "load_feishu_groups_from_env")

    cfg = FeishuBotConfig(
        app_id="cli_test_app_id",
        app_secret=APP_SECRET_VALUE,
        group_chat_ids={"staff": STAFF_CHAT_ID},
    )
    assert APP_SECRET_VALUE not in repr(cfg)
    assert APP_SECRET_VALUE not in str(cfg)

    service, _, _ = _build_service(tmp_path)
    ws_client = build_ws_client(cfg, service)
    assert ws_client._log_level == lark.LogLevel.INFO
