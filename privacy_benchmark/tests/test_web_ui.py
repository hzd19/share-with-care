"""Offline tests for the local workspace and its confirmation lifecycle."""

from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
from pathlib import Path
from unittest.mock import Mock

from dotenv import dotenv_values
from fastapi.testclient import TestClient
import gradio as gr
import pytest

from app import WebUIController, build_demo, create_default_controller
from core.audit_logger import AuditLogger
from core.confirmation import ConfirmationError, ConfirmationManager
from core.privacy_engine import PrivacyEngine
from core.schemas import (
    ActionDecision,
    AudienceScope,
    AuditLogEntry,
    AuthorizationStatus,
    ChannelType,
    CheckResponse,
    CheckStatus,
    ReviewReport,
    RiskItem,
    RiskSeverity,
    SendRequest,
    SendResult,
    SendStatus,
)
from feishu.webhook_sender import FeishuWebhookSender


FINAL = "周五16:00前完成海报校对。"
WEBHOOK = "https://bot.example.invalid/webhook/private-key"
SECRET = "private-signing-secret"
UNCONFIGURED_WEBHOOK = "https://open.feishu.cn/open-apis/bot/v2/hook/another-key"
MANUAL_COPY = "manual_copy"


@pytest.fixture
def controller(monkeypatch):
    def unexpected_call(*args, **kwargs):
        pytest.fail("UI tests must stay offline")

    monkeypatch.setattr("requests.sessions.Session.request", unexpected_call)
    engine = Mock(spec=PrivacyEngine)
    engine.check.return_value = CheckResponse(
        status=CheckStatus.REVISION_SUGGESTED,
        revised_text=FINAL,
        review=ReviewReport(passed=True),
    )
    manager = ConfirmationManager(("staff", "public", MANUAL_COPY))
    sender = Mock(spec=FeishuWebhookSender)
    return WebUIController(engine, manager, sender, private_values=(WEBHOOK, SECRET))


def check(controller, state, alias="public", *, raw_text=FINAL):
    controller.check(
        state, raw_text, "通知交接安排", AudienceScope.PUBLIC_GROUP,
        AuthorizationStatus.UNAUTHORIZED, alias,
    )


@pytest.mark.parametrize(
    ("name", "scope", "authorization", "alias", "expected"),
    [
        ("活动集合登记", AudienceScope.STAFF_INTERNAL, AuthorizationStatus.UNKNOWN, "staff", "周六09:00"),
        ("跨组任务交接", AudienceScope.PUBLIC_GROUP, AuthorizationStatus.UNAUTHORIZED, "public", "周五16:00"),
    ],
)
def test_example_populates_text_and_context(controller, name, scope, authorization, alias, expected):
    state = controller.new_state()
    check(controller, state)
    controller.confirm(state, FINAL, "public", True)
    old_token = state.confirm_token
    example = controller.load_example(state, name)

    assert expected in example.raw_text
    assert example.purpose
    assert (example.audience_scope, example.authorization, example.target_group_alias) == (
        scope, authorization, alias
    )
    assert not state.raw_text and not state.final_text and not state.can_confirm and not state.can_send
    with pytest.raises(ConfirmationError, match="revoked"):
        controller.confirmation_manager.consume_for_send(
            SendRequest(token_id=old_token.token_id, final_text=FINAL, target_group_alias="public")
        )


@pytest.mark.parametrize(
    ("response", "heading"),
    [
        (CheckResponse(status=CheckStatus.NEEDS_CLARIFICATION,
                       clarification_questions=["<script>目的？</script>"]), "需补充信息"),
        (CheckResponse(status=CheckStatus.BLOCKED_ERROR,
                       error_message=f"Traceback: {WEBHOOK} {SECRET}"), "检查异常"),
        (CheckResponse(status=CheckStatus.REVISION_SUGGESTED,
                       revised_text=FINAL, review=ReviewReport(passed=False)), "复查未通过"),
        (CheckResponse(status=CheckStatus.PASS_READY, revised_text=FINAL), "复查未通过"),
    ],
)
def test_unsendable_check_revokes_previous_draft(controller, response, heading):
    state = controller.new_state()
    check(controller, state)
    controller.confirm(state, FINAL, "public", True)
    controller.engine.check.return_value = response

    check(controller, state)
    controller.confirm(state, FINAL, "public", True)
    controller.send(state, FINAL, "public")

    assert state.check_status[0] == heading
    assert heading not in state.result_html
    assert not state.checking
    assert state.final_text == (FINAL if response.review is not None else "")
    assert state.draft_id is None
    assert not state.can_confirm and not state.can_send and not state.user_acknowledged
    assert state.confirm_token is None
    for forbidden in ("<script>", "Traceback", WEBHOOK, SECRET):
        assert forbidden not in state.result_html
    controller.sender.send.assert_not_called()


@pytest.fixture
def check_events(controller):
    demo = build_demo(controller)
    config = demo.get_config_file()
    buttons = {
        component["props"]["value"]: component["id"]
        for component in config["components"]
        if component["type"] == "button"
    }
    dependencies = config["dependencies"]
    start = next(dep for dep in dependencies if (buttons["开始隐私检查"], "click") in dep["targets"])
    finish = next(dep for dep in dependencies if dep["trigger_after"] == start["id"])
    actions = {
        name: next(dep for dep in dependencies if (buttons[name], "click") in dep["targets"])
        for name in ("清空", "载入示例", "确认并锁定", "编辑原文", "微调终稿", "←")
    }
    receipt_id = next(c["id"] for c in config["components"] if c["props"].get("elem_id") == "swc-receipt")
    assert actions["确认并锁定"]["outputs"][5:7] == [buttons["发送至飞书测试群"], receipt_id]
    original_ids = {c["props"].get("elem_id"): c["id"] for c in config["components"]}
    actions["recheck_finish"] = next(
        dep for dep in dependencies if dep["trigger_after"] == actions["←"]["id"]
    )
    actions["final_change"] = next(
        dep for dep in dependencies if (original_ids["swc-final"], "change") in dep["targets"]
    )
    assert finish["outputs"][-5:-2] == [
        original_ids[elem_id] for elem_id in ("swc-raw", "swc-raw-annotated", "swc-edit-raw")
    ]
    session_hash = "two-step-check"
    state = demo.app.state_holder[session_hash][start["inputs"][0]]
    with TestClient(demo.app) as client:
        def invoke(dep, *inputs):
            response = client.post(
                f'{config["api_prefix"]}/run/{dep["api_name"]}',
                json={"fn_index": dep["id"], "data": [None, *inputs], "session_hash": session_hash},
            )
            assert response.status_code == 200, response.text
            return response.json()["data"]

        yield state, start, finish, actions, invoke


@pytest.mark.parametrize("fails", [False, True])
def test_two_step_check_renders_skeleton_then_restores_controls(controller, check_events, fails):
    state, start, finish, _, invoke = check_events
    assert start["queue"] is False and finish["queue"] is True
    assert finish["trigger_only_on_success"] is True
    assert start["show_progress"] == finish["show_progress"] == "hidden"
    assert finish["outputs"] == start["outputs"][:-1]
    assert finish["inputs"] == [start["inputs"][0], start["outputs"][-1]]

    header, skeleton, draft, ack, confirm, send, receipt, button, recheck, raw, annotated, edit, diff, edit_draft, revision = invoke(
        start, FINAL, "通知交接安排", AudienceScope.PUBLIC_GROUP, AuthorizationStatus.UNAUTHORIZED, "public",
    )
    assert revision == state.revision == 1 and state.checking and state.raw_text == FINAL
    assert 'swc-pill swc-loading' in header and header.count("检查中…") == 1
    assert "swc-skeleton-bar" in skeleton and skeleton.count("<span></span>") == 3
    assert "正在本机模型分析风险并生成建议稿…" in skeleton
    assert "正在本机分析隐私风险，请稍候…" in receipt
    assert not any(control["interactive"] for control in (draft, ack, confirm, send, button))
    assert draft["value"] == "" and ack["value"] is False and button["value"] == "检查中…"
    assert raw["visible"] and not annotated["visible"] and not edit["visible"]
    assert not recheck["interactive"]
    assert draft["visible"] and not diff["visible"] and not edit_draft["visible"]
    controller.engine.check.assert_not_called()

    if fails:
        controller.engine.check.side_effect = RuntimeError(f"Traceback: {WEBHOOK} {SECRET}")
    header, result, draft, ack, confirm, send, receipt, button, recheck, raw, annotated, edit, diff, edit_draft = invoke(
        finish, revision,
    )
    status = "检查异常" if fails else "建议修改"
    assert header.count(f'role="status">{status}</span>') == 1 and status not in result
    assert "swc-skeleton" not in result and "请稍候" not in receipt
    assert all(control["interactive"] is (not fails) for control in (draft, ack, confirm))
    assert send["interactive"] is False and draft["value"] == ("" if fails else FINAL)
    assert button["interactive"] is True and button["value"] == "开始隐私检查"
    assert raw["visible"] and not annotated["visible"] and not edit["visible"]
    assert recheck["interactive"] is (not fails)
    assert draft["visible"] and not diff["visible"] and not edit_draft["visible"]
    assert not state.checking and state.revision == revision
    request = controller.engine.check.call_args.args[0]
    assert (request.raw_text, request.context.purpose, request.context.audience_scope,
            request.context.authorization, request.context.target_group_alias) == (
        FINAL, "通知交接安排", AudienceScope.PUBLIC_GROUP, AuthorizationStatus.UNAUTHORIZED, "public",
    )
    assert WEBHOOK not in result and SECRET not in result


@pytest.mark.parametrize(("scope", "final_text", "message"), [
    (AudienceScope.STAFF_INTERNAL, FINAL, "该草稿未按公开群受众检查，发送至公开群前请重新检查"),
    (AudienceScope.PUBLIC_GROUP, FINAL + " 联系13812345678", "最终稿仍包含未授权敏感信息，请修改后再确认"),
    (AudienceScope.PUBLIC_GROUP, FINAL, "<b>确认失败</b>"),
])
def test_confirmation_rejection_updates_receipt_and_disables_send(
    controller, check_events, monkeypatch, scope, final_text, message,
):
    state, start, finish, actions, invoke = check_events
    *_, revision = invoke(
        start, FINAL, "通知交接安排", scope, AuthorizationStatus.UNAUTHORIZED,
        "staff" if scope is AudienceScope.STAFF_INTERNAL else "public",
    )
    invoke(finish, revision)
    if message.startswith("<"):
        monkeypatch.setattr(controller.confirmation_manager, "confirm", Mock(side_effect=ConfirmationError(message)))

    _, _, draft, ack, confirm, send, receipt, _, recheck = invoke(actions["确认并锁定"], final_text, "public", True)

    assert 'class="swc-receipt swc-warn" role="status"' in receipt
    assert escape(message) in receipt and "<b>" not in receipt
    assert "value" not in draft and ack["value"] is False and confirm["interactive"] is True
    assert send["interactive"] is False and state.confirm_token is None
    assert recheck["interactive"]
    controller.sender.send.assert_not_called()


@pytest.mark.parametrize("action", ["编辑原文", "清空", "载入示例"])
def test_annotated_original_switches_back_to_editor_and_revokes_confirmation(
    controller, check_events, action,
):
    state, start, finish, actions, invoke = check_events
    raw_text = "宿舍号<412>，联系号码"
    controller.engine.check.return_value.risks = [
        RiskItem(span_text="宿舍号<412>", severity=RiskSeverity.HIGH, reason="仅供内部登记"),
        RiskItem(span_text="联系号码", severity=RiskSeverity.LOW, reason="可用群内回复"),
    ]
    *_, revision = invoke(
        start, raw_text, "通知交接安排", AudienceScope.PUBLIC_GROUP, AuthorizationStatus.UNAUTHORIZED, MANUAL_COPY,
    )
    _, result, _, _, _, _, _, _, recheck, raw, annotation, edit, diff, edit_draft = invoke(finish, revision)
    assert not raw["visible"] and annotation["visible"] and edit["visible"] and recheck["interactive"]
    assert diff["visible"] and edit_draft["visible"]
    assert '<mark class="swc-mark swc-sev-high">宿舍号&lt;412&gt;' in annotation["value"]
    assert '<mark class="swc-mark">联系号码' in annotation["value"]
    assert '<sup class="swc-badge swc-sev-high">1</sup> 仅供内部登记' in result
    assert '<sup class="swc-badge">2</sup> 可用群内回复' in result
    assert all(text not in result for text in ("宿舍号", "联系号码", "swc-mark"))

    invoke(actions["确认并锁定"], FINAL, MANUAL_COPY, True)
    token = state.confirm_token
    assert state.can_send
    args = {"载入示例": ["活动集合登记"], "编辑原文": [FINAL]}.get(action, [])
    *outputs, diff, edit_draft = invoke(actions[action], *args)
    restored = outputs[-3] if action == "编辑原文" else outputs[0]
    assert restored["visible"] and not outputs[-2]["visible"] and not outputs[-1]["visible"]
    assert outputs[-2]["value"] == "" and not state.annotated_html and not state.can_send
    if action == "编辑原文":
        assert outputs[-4]["interactive"]
        assert "value" not in restored and "value" not in outputs[2]
        assert outputs[3]["value"] is False and outputs[5]["interactive"] is False
    else:
        assert not diff["visible"] and not edit_draft["visible"]
    with pytest.raises(ConfirmationError, match="revoked"):
        controller.confirmation_manager.consume_for_send(
            SendRequest(token_id=token.token_id, final_text=FINAL,
                        target_group_alias=MANUAL_COPY, channel=ChannelType.MANUAL_COPY),
        )


def test_unapproved_draft_can_be_edited_and_is_locked_until_rechecked(controller, check_events):
    state, start, finish, actions, invoke = check_events
    context = ("通知交接安排", AudienceScope.PUBLIC_GROUP, AuthorizationStatus.UNAUTHORIZED, MANUAL_COPY)
    response = controller.engine.check.return_value
    response.review.passed = False
    *_, revision = invoke(start, FINAL, *context)
    result = invoke(finish, revision)
    assert result[2]["value"] == FINAL and result[2]["interactive"]
    assert result[2]["label"] == "待复查稿"
    assert not result[4]["interactive"] and not result[5]["interactive"]
    assert result[8]["interactive"]
    assert state.draft_id is None and not state.can_confirm

    edited = FINAL + " 请在群里确认。"
    response.review.passed = True
    response.revised_text = edited
    _, revision, *_ = invoke(actions["←"], edited, *context)
    invoke(actions["recheck_finish"], revision)
    assert state.final_text == edited and state.can_confirm
    assert controller.engine.check.call_args.args[0].raw_text == edited


def test_recheck_final_uses_edited_draft_and_revokes_previous_token(controller, check_events):
    state, start, finish, actions, invoke = check_events
    context = ("通知交接安排", AudienceScope.PUBLIC_GROUP, AuthorizationStatus.UNAUTHORIZED, MANUAL_COPY)
    *_, revision = invoke(start, FINAL, *context)
    invoke(finish, revision)
    edited = FINAL + " 请在群里确认进度。"
    change = actions["final_change"]
    assert not invoke(change, "  ", MANUAL_COPY)[-1]["interactive"]
    assert invoke(change, edited, MANUAL_COPY)[-1]["interactive"]
    invoke(actions["确认并锁定"], FINAL, MANUAL_COPY, True)
    token = state.confirm_token
    assert state.can_send

    recheck_start, recheck_finish = actions["←"], actions["recheck_finish"]
    assert not recheck_start["queue"] and recheck_finish["queue"]
    assert recheck_finish["trigger_only_on_success"] and recheck_finish["outputs"] == finish["outputs"]
    assert recheck_finish["inputs"] == [recheck_start["outputs"][0], recheck_start["outputs"][1]]
    assert recheck_start["inputs"] == [start["inputs"][0], finish["outputs"][2], *start["inputs"][2:]]
    assert invoke(recheck_start, "  ", *context)[1] is None
    assert state.revision == revision and state.confirm_token == token

    _, new_revision, raw, annotation, edit, recheck, header, loading, draft, ack, confirm, send, *_ = invoke(
        recheck_start, edited, *context,
    )
    assert new_revision == revision + 1 and state.checking and state.raw_text == edited
    assert raw["value"] == edited and raw["visible"]
    assert not annotation["visible"] and not edit["visible"] and not recheck["interactive"]
    assert "检查中…" in header and "swc-skeleton" in loading
    assert not any(control["interactive"] for control in (draft, ack, confirm, send))
    assert not state.can_send and controller.engine.check.call_count == 1
    with pytest.raises(ConfirmationError, match="revoked"):
        controller.confirmation_manager.consume_for_send(
            SendRequest(token_id=token.token_id, final_text=FINAL,
                        target_group_alias=MANUAL_COPY, channel=ChannelType.MANUAL_COPY),
        )

    controller.engine.check.return_value.revised_text = edited
    _, result, draft, ack, confirm, send, _, _, recheck, raw, *_ = invoke(recheck_finish, new_revision)
    assert controller.engine.check.call_args.args[0].raw_text == edited
    assert controller.engine.check.call_count == 2 and not state.checking
    assert "swc-skeleton" not in result and recheck["interactive"] and raw["visible"]
    assert draft["value"] == edited and confirm["interactive"]
    assert ack["value"] is False and not send["interactive"]


@pytest.mark.parametrize("replacement", ["集合点", "<img src=x onerror=alert(1)>"])
def test_final_replacement_matches_source_badge_and_edit_restores_plain_draft(
    controller, check_events, replacement,
):
    state, start, finish, actions, invoke = check_events
    response = controller.engine.check.return_value
    response.risks = [
        RiskItem(span_text="旧址", severity=RiskSeverity.HIGH, reason="避免公开住址"),
    ]
    response.revised_text = f"地点：{replacement}。"
    *_, revision = invoke(
        start, "地点：旧址。", "通知集合", AudienceScope.PUBLIC_GROUP,
        AuthorizationStatus.UNAUTHORIZED, MANUAL_COPY,
    )
    outputs = invoke(finish, revision)
    draft, annotation, preview, edit = outputs[2], outputs[-4], outputs[-2], outputs[-1]
    badge = '<sup class="swc-badge swc-sev-high">1</sup>'
    assert badge in annotation["value"] and badge in outputs[1]
    assert preview["value"] == f'地点：<mark class="swc-diff-replace">{escape(replacement)}{badge}</mark>。'
    assert preview["visible"] and edit["visible"] and not draft["visible"]
    assert draft["value"] == state.final_text == response.revised_text

    editor, preview, edit = invoke(actions["微调终稿"])
    assert editor["visible"] and editor["interactive"] and "value" not in editor
    assert not preview["visible"] and not edit["visible"]
    assert state.final_text == response.revised_text


def test_final_deletion_marker_is_preview_only_and_copy_uses_clean_draft(controller, check_events):
    state, start, finish, actions, invoke = check_events
    context = ("通知交接安排", AudienceScope.PUBLIC_GROUP, AuthorizationStatus.UNAUTHORIZED, MANUAL_COPY)
    response = controller.engine.check.return_value
    response.risks = [RiskItem(span_text="宿舍号：412。", reason="无需公开")]
    *_, revision = invoke(start, FINAL + "宿舍号：412。", *context)
    outputs = invoke(finish, revision)
    draft, preview, edit = outputs[2], outputs[-2], outputs[-1]
    assert preview["value"] == (
        FINAL + '<span class="swc-diff-omitted">已省略<sup class="swc-badge">1</sup></span>'
    )
    assert preview["visible"] and edit["visible"] and not draft["visible"]
    assert draft["value"] == state.final_text == FINAL
    invoke(actions["确认并锁定"], draft["value"], MANUAL_COPY, True)
    assert state.can_send
    assert list(controller.send_updates(state, draft["value"], MANUAL_COPY)) == ["", FINAL]
    controller.sender.send.assert_not_called()

    outputs = invoke(actions["←"], draft["value"], *context)
    assert outputs[2]["value"] == FINAL and outputs[8]["visible"]
    assert not outputs[-2]["visible"] and not outputs[-1]["visible"]


@pytest.mark.parametrize("action", ["清空", "载入示例"])
@pytest.mark.parametrize("while_running", [False, True])
def test_stale_check_skips_every_output(controller, check_events, action, while_running):
    state, start, finish, reset_events, invoke = check_events
    *_, revision = invoke(
        start, FINAL, "通知交接安排", AudienceScope.PUBLIC_GROUP, AuthorizationStatus.UNAUTHORIZED, "public",
    )

    def reset():
        args = [] if action == "清空" else ["活动集合登记"]
        outputs = invoke(reset_events[action], *args)[:-2]
        assert "待检查" in outputs[5]
        assert outputs[-4]["interactive"] is True and outputs[-4]["value"] == "开始隐私检查"
        assert not outputs[-3]["interactive"]
        assert outputs[0]["visible"] and not outputs[-2]["visible"] and not outputs[-1]["visible"]

    if while_running:
        def complete(_request):
            # Model a second browser request with its own Gradio event context.
            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(reset).result()
            return controller.engine.check.return_value

        controller.engine.check.side_effect = complete
    else:
        reset()

    skipped = invoke(finish, revision)
    assert len(skipped) == len(finish["outputs"])
    assert all(value in (gr.skip(), gr.update(props=gr.skip())) for value in skipped)
    assert controller.engine.check.call_count == int(while_running)
    assert state.revision == revision + 1 and state.check_status[0] == "待检查"
    assert not state.checking and not state.can_confirm and not state.raw_text and not state.final_text


@pytest.mark.parametrize("status", [SendStatus.SENT, SendStatus.UNKNOWN])
def test_confirm_and_send_disables_before_delivery(controller, status):
    state = controller.new_state()
    check(controller, state)
    assert state.final_text == FINAL
    assert state.can_confirm and not state.can_send
    controller.confirm(state, FINAL, "public", True)
    assert state.can_send and state.user_acknowledged

    def deliver(request, manager):
        assert state.confirm_token is None and not state.can_send
        controller.send(state, FINAL, "public")
        manager.consume_for_send(request)
        return SendResult(status=status, target_group_alias="public", message=f"{WEBHOOK} {SECRET}")

    controller.sender.send.side_effect = deliver
    updates = controller.send_updates(state, FINAL, "public")
    next(updates)
    assert not state.can_send
    controller.sender.send.assert_not_called()
    list(updates)
    controller.send(state, FINAL, "public")

    controller.sender.send.assert_called_once()
    assert status.name in state.delivery_html
    assert WEBHOOK not in state.delivery_html and SECRET not in state.delivery_html
    if status is SendStatus.UNKNOWN:
        assert "人工核查" in state.delivery_html
        assert "勿直接重发" in state.delivery_html
    assert not state.sending and not state.can_send and not state.user_acknowledged


@pytest.mark.parametrize(
    ("event", "text", "old_alias", "alias", "cta"),
    [
        ("input", FINAL + " 已更新", "public", "public", "发送至飞书测试群"),
        ("change", FINAL + " ", "public", "public", "发送至飞书测试群"),
        ("target", FINAL, "public", "staff", "发送至飞书测试群"),
        ("target", FINAL, "public", MANUAL_COPY, "复制确认稿"),
        ("target", FINAL, MANUAL_COPY, "public", "发送至飞书测试群"),
    ],
)
def test_edit_or_target_change_revokes_confirmation(controller, event, text, old_alias, alias, cta):
    demo = build_demo(controller)
    config = demo.get_config_file()
    props = {component["id"]: component["props"] for component in config["components"]}
    state_id = next(component["id"] for component in config["components"] if component["type"] == "state")
    props = {key: value.get("label") or value.get("value") for key, value in props.items()}
    final = next(key for key, label in props.items() if label == "最终发送稿（可微调）")
    target = next(key for key, label in props.items() if label == "目标渠道")
    acknowledge = next(key for key, label in props.items() if label == "我已核对最终稿内容与目标渠道")
    send = next(key for key, label in props.items() if label == "发送至飞书测试群")
    trigger = (target, "input") if event == "target" else (final, event)
    dependency = next(dep for dep in config["dependencies"] if trigger in dep["targets"])
    assert dependency["inputs"] == [state_id, final, target]
    assert dependency["trigger_mode"] == "always_last"

    session_hash = "edit-confirmed-draft"
    state = demo.app.state_holder[session_hash][state_id]
    check(controller, state, old_alias)
    controller.confirm(state, FINAL, old_alias, True)
    old_token = state.confirm_token

    with TestClient(demo.app) as client:
        def edit(value, group):
            response = client.post(
                f'{config["api_prefix"]}/run/{dependency["api_name"]}',
                json={
                    "fn_index": dependency["id"],
                    "data": [None, value, group],
                    "session_hash": session_hash,
                },
            )
            assert response.status_code == 200, response.text
            return dict(zip(dependency["outputs"], response.json()["data"]))

        same = edit(FINAL, old_alias)
        assert "value" not in same[acknowledge] and "interactive" not in same[send]
        assert state.confirm_token == old_token and state.user_acknowledged and state.can_send

        changed = edit(text, alias)
        assert changed[acknowledge]["value"] is False
        assert changed[send]["interactive"] is False
        assert changed[send]["value"] == cta
        assert "value" not in changed[final]
        assert any("内容或目标渠道已变更，请重新确认" in value
                   for value in changed.values() if isinstance(value, str))

    assert state.can_confirm and not state.can_send
    assert state.confirm_token is None and not state.user_acknowledged
    with pytest.raises(ConfirmationError, match="revoked"):
        controller.confirmation_manager.consume_for_send(
            SendRequest(token_id=old_token.token_id, final_text=FINAL, target_group_alias=old_alias)
        )
    controller.sender.send.assert_not_called()


@pytest.mark.parametrize("edited_text", [FINAL + " 已更新", FINAL + " "])
def test_send_rejects_changed_payload_before_edit_callback(controller, edited_text):
    state = controller.new_state()
    check(controller, state)
    controller.confirm(state, FINAL, "public", True)

    controller.send(state, edited_text, "public")

    assert "REJECTED" in state.delivery_html
    assert not state.can_send
    controller.sender.send.assert_not_called()


def test_result_escapes_model_fields_and_redacts_credentials(controller):
    state = controller.new_state()
    markup = '<img src=x onerror="alert(1)">'
    response = controller.engine.check.return_value
    response.risks = [
        RiskItem(span_text=markup, reason=f"{WEBHOOK} {SECRET}"),
        RiskItem(span_text="private-key", reason="Webhook 凭据"),
        RiskItem(span_text="signing", reason="签名密钥"),
    ]
    response.kept_summary = [markup]
    response.omitted_summary = [markup]
    response.review.info_loss_warnings = [markup]
    response.revised_text = f"{FINAL} {WEBHOOK} {SECRET} {UNCONFIGURED_WEBHOOK}"

    check(controller, state, raw_text=f"{markup} {WEBHOOK} {SECRET} {UNCONFIGURED_WEBHOOK}")

    assert state.result_html.count(escape(markup)) == 2
    assert f'<mark class="swc-mark">{escape(markup)}<sup class="swc-badge">1</sup></mark>' in state.annotated_html
    for forbidden in (markup, WEBHOOK, SECRET, UNCONFIGURED_WEBHOOK, "private-key", "signing", "another-key"):
        assert forbidden not in state.result_html
        assert forbidden not in state.annotated_html
    for forbidden in (WEBHOOK, SECRET, UNCONFIGURED_WEBHOOK):
        assert forbidden not in state.final_text


def test_inline_risks_follow_source_order_without_repeating_spans(controller):
    state = controller.new_state()
    controller.audit_logger = Mock(spec=AuditLogger)
    span = "备用电话"
    raw_text = f"<原文> {span}\n宿舍号 & {span}"
    second_start = raw_text.rindex(span)
    response = controller.engine.check.return_value
    response.risks = [
        RiskItem(span_text=span, start_idx=second_start, end_idx=second_start + len(span),
                 reason="第二处理由"),
        RiskItem(span_text="稿外<片段>", reason="无法<定位>"),
        RiskItem(span_text=span, start_idx=0, end_idx=len(span), reason="第一处理由"),
        RiskItem(span_text="宿舍号", severity=RiskSeverity.HIGH, reason="无需公开"),
        RiskItem(span_text="原文", severity=RiskSeverity.LOW,
                 recommended_action=ActionDecision.KEEP, reason="保留意见"),
    ]
    response.kept_summary = ["日期", "<集合地点>"]
    response.omitted_summary = ["重复摘要"]

    check(controller, state, raw_text=raw_text)

    assert state.raw_text == raw_text
    assert state.annotated_html == (
        '&lt;原文&gt; '
        '<mark class="swc-mark">备用电话<sup class="swc-badge">1</sup></mark>\n'
        '<mark class="swc-mark swc-sev-high">宿舍号<sup class="swc-badge swc-sev-high">2</sup></mark> &amp; '
        '<mark class="swc-mark">备用电话<sup class="swc-badge">3</sup></mark>'
    )
    assert state.result_html == (
        '<div class="swc-result"><ol class="swc-reasons">'
        '<li><sup class="swc-badge">1</sup> 第一处理由</li>'
        '<li><sup class="swc-badge swc-sev-high">2</sup> 无需公开</li>'
        '<li><sup class="swc-badge">3</sup> 第二处理由</li>'
        '<li><sup class="swc-badge">4</sup> 稿外&lt;片段&gt; · 无法&lt;定位&gt;</li></ol>'
        '<p class="swc-kept"><span class="swc-kept-tag">保留</span> 日期 · &lt;集合地点&gt;</p></div>'
    )
    audit = controller.audit_logger.log.call_args.args[0].model_dump_json()
    assert all(text not in audit for text in ("<原文>", span, "宿舍号", "稿外<片段>"))


def test_overlapping_risk_reasons_survive_without_overlapping_marks(controller):
    state = controller.new_state()
    response = controller.engine.check.return_value
    response.risks = [
        RiskItem(span_text="甲乙", reason="搜索避开已定位片段"),
        RiskItem(span_text="甲乙", start_idx=0, end_idx=2, reason="使用有效索引"),
        RiskItem(span_text="乙甲", start_idx=1, end_idx=3, reason="交叠片段的理由"),
    ]
    response.review = ReviewReport(
        passed=False,
        residual_risks=[RiskItem(span_text="<稿内敏感信息>", reason="复查<未通过>")],
        info_loss_warnings=["<遗漏提醒>"],
    )

    check(controller, state, raw_text="甲乙甲乙")

    details = state.result_html
    assert state.annotated_html.count('<mark class="swc-mark">') == 2
    assert "乙甲" not in details
    assert '<sup class="swc-badge">1</sup> 使用有效索引' in details
    assert '<sup class="swc-badge">2</sup> 搜索避开已定位片段' in details
    assert '<sup class="swc-badge">3</sup> 交叠片段的理由' in details
    assert '&lt;稿内敏感信息&gt; · 复查&lt;未通过&gt;' in details
    assert '<ul class="swc-review"><li>&lt;遗漏提醒&gt;</li></ul>' in details
    assert state.check_status[0] == "复查未通过" and not state.can_confirm


@pytest.mark.parametrize("kept_summary", [[], ["日期"]])
def test_pass_ready_without_actionable_risks_shows_compact_result(controller, kept_summary):
    state = controller.new_state()
    response = controller.engine.check.return_value
    response.status = CheckStatus.PASS_READY
    response.risks = [RiskItem(span_text=FINAL, reason="保留理由", recommended_action=ActionDecision.KEEP)]
    response.kept_summary = kept_summary
    response.omitted_summary = ["重复摘要"]

    check(controller, state)

    assert "未发现需要修改的隐私风险。" in state.result_html
    assert not state.annotated_html
    assert ("swc-kept-tag" in state.result_html) is bool(kept_summary)
    for forbidden in ("swc-mark", "swc-divider", "保留理由", "重复摘要"):
        assert forbidden not in state.result_html


def test_build_demo_config_and_event_wiring(controller):
    demo = build_demo(controller)
    assert isinstance(demo, gr.Blocks)
    config = demo.get_config_file()
    props = {component["id"]: component["props"] for component in config["components"]}
    target = next(key for key, value in props.items() if value.get("label") == "目标渠道")
    final = next(key for key, value in props.items() if value.get("label") == "最终发送稿（可微调）")
    send = next(key for key, value in props.items() if value.get("value") == "发送至飞书测试群")
    assert props[target]["choices"] == [
        ("工作人员测试群 (staff)", "staff"), ("模拟公开大群 (public)", "public"),
        ("手动复制（微信 / QQ）", MANUAL_COPY),
    ]
    assert props[final]["interactive"] is False and props[send]["interactive"] is False
    for event in ((final, "input"), (target, "input")):
        assert any(event in dependency["targets"] and send in dependency["outputs"]
                   for dependency in config["dependencies"])
    assert all(dependency["api_visibility"] == "private" for dependency in config["dependencies"])
    serialized = json.dumps(config, default=str)
    assert WEBHOOK not in serialized and SECRET not in serialized
    example = next(value for value in props.values() if value.get("label") == "示例")
    assert example["container"] is False and example["min_width"] == 165
    purpose = next(value for value in props.values() if value.get("label") == "分享目的")
    assert purpose["lines"] == purpose["max_lines"] == 1
    ids = {value["elem_id"]: value for value in props.values() if value.get("elem_id")}
    assert ids["swc-raw"]["visible"]
    assert not ids["swc-raw-annotated"]["visible"] and not ids["swc-edit-raw"]["visible"]
    assert ids["swc-recheck-final"]["visible"] and not ids["swc-recheck-final"]["interactive"]
    assert ids["swc-recheck-final"]["value"] == "←"
    shell = next(node for node in config["layout"]["children"] if props[node["id"]].get("elem_id") == "swc-shell")
    workspace = next(node for node in shell["children"] if props[node["id"]].get("elem_id") == "swc-workspace")
    left, transfer, right = workspace["children"]
    assert all("swc-card" in props[card["id"]]["elem_classes"] for card in (left, right))
    assert props[transfer["id"]]["elem_id"] == "swc-transfer-slot"
    assert [props[node["id"]]["elem_id"] for node in transfer["children"]] == ["swc-recheck-final"]
    assert ids["swc-raw-annotated"]["label"] == "待分享原文（已标出风险）"
    controller.engine.check.assert_not_called()
    controller.sender.send.assert_not_called()


def test_fresh_env_defaults_to_manual_copy_and_loads_examples(monkeypatch, tmp_path):
    template = Path(__file__).resolve().parents[2] / ".env.example"
    env_path = tmp_path / ".env"
    env_path.write_bytes(template.read_bytes())
    for key in dotenv_values(env_path):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("dotenv.main.find_dotenv", lambda: str(env_path))

    controller = create_default_controller()
    demo = build_demo(controller)
    components = demo.get_config_file()["components"]
    target = next(c for c in components if c["props"].get("label") == "目标渠道")
    assert target["props"]["value"] == MANUAL_COPY
    assert target["props"]["choices"] == [("手动复制（微信 / QQ）", MANUAL_COPY)]
    buttons = {c["props"]["value"]: c["id"] for c in components if c["type"] == "button"}
    assert set(buttons) == {"载入示例", "清空", "开始隐私检查", "确认并锁定", "复制确认稿", "编辑原文", "微调终稿", "←"}
    load = next(fn for fn in demo.fns.values() if (buttons["载入示例"], "click") in fn.targets)
    state = controller.new_state()
    for name in ("活动集合登记", "跨组任务交接"):
        outputs = dict(zip((component._id for component in load.outputs), load.fn(state, name)))
        assert outputs[target["id"]] == MANUAL_COPY
        assert outputs[buttons["复制确认稿"]]["value"] == "复制确认稿"

    controller.engine = Mock(spec=PrivacyEngine)
    controller.engine.check.return_value = CheckResponse(
        status=CheckStatus.PASS_READY, revised_text=FINAL, review=ReviewReport(passed=True),
    )
    controller.audit_logger = None
    check(controller, state, MANUAL_COPY)
    controller.confirm(state, FINAL, MANUAL_COPY, True)
    assert state.can_send and state.confirm_token.target_group_alias == MANUAL_COPY


def test_manual_copy_requires_confirmed_unchanged_text_and_consumes_once(controller, tmp_path):
    logger = AuditLogger(tmp_path / "audit.jsonl")
    controller.audit_logger = Mock(spec=AuditLogger, wraps=logger)
    consume_for_send = controller.confirmation_manager.consume_for_send
    consume = Mock(wraps=consume_for_send)
    controller.confirmation_manager.consume_for_send = consume
    demo = build_demo(controller)
    config = demo.get_config_file()
    components = {c["id"]: c for c in config["components"]}
    send = next(c for c in components.values() if c["props"].get("value") == "发送至飞书测试群")
    click = next(dep for dep in config["dependencies"] if (send["id"], "click") in dep["targets"])
    clipboard = next(dep for dep in config["dependencies"] if dep["trigger_after"] == click["id"])
    assert clipboard["trigger_only_on_success"] and not clipboard["backend_fn"]
    assert clipboard["inputs"] == [click["outputs"][-1]]
    assert components[clipboard["inputs"][0]]["props"]["visible"] is False
    assert "navigator.clipboard.writeText(text)" in clipboard["js"]

    state = controller.new_state()

    def copy(text=FINAL):
        return list(demo.fns[click["id"]].fn(state, text, MANUAL_COPY))

    review = controller.engine.check.return_value.review
    review.passed = False
    check(controller, state, MANUAL_COPY)
    controller.confirm(state, FINAL, MANUAL_COPY, True)
    assert not state.can_confirm and [update[-1] for update in copy()] == [""]

    review.passed = True
    check(controller, state, MANUAL_COPY)
    controller.confirm(state, FINAL, MANUAL_COPY, False)
    assert state.confirm_token is None and [update[-1] for update in copy()] == [""]

    pii_edit = FINAL + " 联系13812345678"
    controller.confirm(state, pii_edit, MANUAL_COPY, True)
    assert "最终稿仍包含未授权敏感信息" in state.delivery_html
    assert state.confirm_token is None and [update[-1] for update in copy(pii_edit)] == [""]

    controller.confirm(state, FINAL, MANUAL_COPY, True)
    assert [update[-1] for update in copy(FINAL + " ")] == ["", ""]
    assert state.delivery_status is SendStatus.REJECTED
    consume.assert_not_called()

    edited = FINAL + " 请组内核对。"
    controller.confirm(state, edited, MANUAL_COPY, True)
    token = state.confirm_token
    updates = copy(edited)
    assert [update[-1] for update in updates] == ["", edited]
    final = dict(zip(click["outputs"], updates[-1]))
    receipt = next(c["id"] for c in components.values() if c["props"].get("elem_id") == "swc-receipt")
    assert "已复制到剪贴板，请手动粘贴至微信 / QQ 发送。" in final[receipt]
    assert not final[send["id"]]["interactive"]
    request = SendRequest(token_id=token.token_id, final_text=edited,
                          target_group_alias=MANUAL_COPY, channel=ChannelType.MANUAL_COPY)
    consume.assert_called_once_with(request)
    with pytest.raises(ConfirmationError, match="No active confirmation token"):
        consume_for_send(request)
    assert [update[-1] for update in copy(edited)] == [""]
    consume.assert_called_once()
    assert not state.can_send
    controller.sender.send.assert_not_called()

    entries = [call.args[0] for call in controller.audit_logger.log.call_args_list]
    sent, = [entry for entry in entries if entry.send_status is SendStatus.SENT]
    assert (sent.channel, sent.target_group_alias) == (ChannelType.MANUAL_COPY, MANUAL_COPY)
    assert entries[-1].is_duplicate_blocked and entries[-1].send_status is SendStatus.REJECTED
    contents = logger.log_path.read_text()
    stored = [AuditLogEntry.model_validate_json(line) for line in contents.splitlines()]
    assert sum(entry.channel is ChannelType.MANUAL_COPY and entry.send_status is SendStatus.SENT
               for entry in stored) == 1
    assert all(text not in contents for text in (FINAL, edited, pii_edit, token.token_id))
