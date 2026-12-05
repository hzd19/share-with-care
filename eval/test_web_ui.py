"""Offline tests for the local workspace and its confirmation lifecycle."""

from html import escape
import json
from unittest.mock import Mock

from fastapi.testclient import TestClient
import gradio as gr
import pytest

from app import WebUIController, build_demo
from core.confirmation import ConfirmationError, ConfirmationManager
from core.privacy_engine import PrivacyEngine
from core.schemas import (
    AudienceScope,
    AuthorizationStatus,
    CheckResponse,
    CheckStatus,
    ReviewReport,
    RiskItem,
    SendRequest,
    SendResult,
    SendStatus,
)
from feishu.webhook_sender import FeishuWebhookSender


FINAL = "周五16:00前完成海报校对。"
WEBHOOK = "https://bot.example.invalid/webhook/private-key"
SECRET = "private-signing-secret"
UNCONFIGURED_WEBHOOK = "https://open.feishu.cn/open-apis/bot/v2/hook/another-key"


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
    manager = ConfirmationManager(("staff", "public"))
    sender = Mock(spec=FeishuWebhookSender)
    return WebUIController(engine, manager, sender, private_values=(WEBHOOK, SECRET))


def check(controller, state):
    controller.check(
        state, FINAL, "通知交接安排", AudienceScope.PUBLIC_GROUP,
        AuthorizationStatus.UNAUTHORIZED, "public",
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
    assert not state.final_text and not state.can_confirm and not state.can_send
    with pytest.raises(ConfirmationError, match="revoked"):
        controller.confirmation_manager.consume_for_send(
            SendRequest(token_id=old_token.token_id, final_text=FINAL, target_group_alias="public")
        )


@pytest.mark.parametrize(
    ("response", "heading"),
    [
        (CheckResponse(status=CheckStatus.NEEDS_CLARIFICATION,
                       clarification_questions=["<script>目的？</script>"]), "需补充情境"),
        (CheckResponse(status=CheckStatus.BLOCKED_ERROR,
                       error_message=f"Traceback: {WEBHOOK} {SECRET}"), "检查未完成"),
        (CheckResponse(status=CheckStatus.REVISION_SUGGESTED,
                       revised_text=FINAL, review=ReviewReport(passed=False)), "复查未通过"),
        (CheckResponse(status=CheckStatus.PASS_READY, revised_text=FINAL), "复查未通过"),
    ],
)
def test_unsendable_check_clears_previous_draft(controller, response, heading):
    state = controller.new_state()
    check(controller, state)
    controller.confirm(state, FINAL, "public", True)
    controller.engine.check.return_value = response

    check(controller, state)
    controller.confirm(state, FINAL, "public", True)
    controller.send(state, FINAL, "public")

    assert heading in state.result_html
    assert not state.checking
    assert state.final_text == ""
    assert not state.can_confirm and not state.can_send and not state.user_acknowledged
    assert state.confirm_token is None
    for forbidden in ("<script>", "Traceback", WEBHOOK, SECRET):
        assert forbidden not in state.result_html
    controller.sender.send.assert_not_called()


def test_check_loading_and_exception_reset_controls(controller):
    state = controller.new_state()
    controller.engine.check.side_effect = RuntimeError(f"Traceback: {WEBHOOK} {SECRET}")
    updates = controller.check_updates(
        state, FINAL, "通知交接安排", AudienceScope.PUBLIC_GROUP,
        AuthorizationStatus.UNAUTHORIZED, "public",
    )
    next(updates)
    assert state.checking and not state.can_confirm and not state.can_send

    list(updates)
    assert not state.checking
    assert "检查未完成" in state.result_html
    assert WEBHOOK not in state.result_html and SECRET not in state.result_html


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
    ("event", "text", "alias"),
    [
        ("input", FINAL + " 已更新", "public"),
        ("change", FINAL + " ", "public"),
        ("target", FINAL, "staff"),
    ],
)
def test_edit_or_target_change_revokes_confirmation(controller, event, text, alias):
    demo = build_demo(controller)
    config = demo.get_config_file()
    props = {component["id"]: component["props"] for component in config["components"]}
    state_id = next(component["id"] for component in config["components"] if component["type"] == "state")
    props = {key: value.get("label") or value.get("value") for key, value in props.items()}
    final = next(key for key, label in props.items() if label == "最终发送稿（可微调）")
    target = next(key for key, label in props.items() if label == "目标飞书群")
    acknowledge = next(key for key, label in props.items() if label == "我已核对最终稿内容与目标群")
    send = next(key for key, label in props.items() if label == "发送至飞书测试群")
    trigger = (target, "change") if event == "target" else (final, event)
    dependency = next(dep for dep in config["dependencies"] if trigger in dep["targets"])
    assert dependency["inputs"] == [state_id, final, target]
    assert dependency["trigger_mode"] == "always_last"

    session_hash = "edit-confirmed-draft"
    state = demo.app.state_holder[session_hash][state_id]
    check(controller, state)
    controller.confirm(state, FINAL, "public", True)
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

        same = edit(FINAL, "public")
        assert "value" not in same[acknowledge] and "interactive" not in same[send]
        assert state.confirm_token == old_token and state.user_acknowledged and state.can_send

        changed = edit(text, alias)
        assert changed[acknowledge]["value"] is False
        assert changed[send]["interactive"] is False
        assert "value" not in changed[final]
        assert any("内容或目标群已变更，请重新确认" in value
                   for value in changed.values() if isinstance(value, str))

    assert state.can_confirm and not state.can_send
    assert state.confirm_token is None and not state.user_acknowledged
    with pytest.raises(ConfirmationError, match="revoked"):
        controller.confirmation_manager.consume_for_send(
            SendRequest(token_id=old_token.token_id, final_text=FINAL, target_group_alias="public")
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
    response.risks = [RiskItem(span_text=markup, reason=f"{WEBHOOK} {SECRET}")]
    response.kept_summary = [markup]
    response.omitted_summary = [markup]
    response.review.info_loss_warnings = [markup]
    response.revised_text = f"{FINAL} {WEBHOOK} {SECRET} {UNCONFIGURED_WEBHOOK}"

    check(controller, state)

    assert state.result_html.count(escape(markup)) == 4
    for forbidden in (markup, WEBHOOK, SECRET):
        assert forbidden not in state.result_html
    for forbidden in (WEBHOOK, SECRET, UNCONFIGURED_WEBHOOK):
        assert forbidden not in state.final_text


def test_build_demo_config_and_event_wiring(controller):
    demo = build_demo(controller)
    assert isinstance(demo, gr.Blocks)
    config = demo.get_config_file()
    props = {component["id"]: component["props"] for component in config["components"]}
    target = next(key for key, value in props.items() if value.get("label") == "目标飞书群")
    final = next(key for key, value in props.items() if value.get("label") == "最终发送稿（可微调）")
    send = next(key for key, value in props.items() if value.get("value") == "发送至飞书测试群")
    assert props[target]["choices"] == [
        ("工作人员测试群 (staff)", "staff"), ("模拟公开大群 (public)", "public"),
    ]
    assert props[final]["interactive"] is False and props[send]["interactive"] is False
    for event in ((final, "input"), (target, "change")):
        assert any(event in dependency["targets"] and send in dependency["outputs"]
                   for dependency in config["dependencies"])
    assert all(dependency["api_visibility"] == "private" for dependency in config["dependencies"])
    serialized = json.dumps(config, default=str)
    assert WEBHOOK not in serialized and SECRET not in serialized
    example = next(value for value in props.values() if value.get("label") == "示例")
    assert example["container"] is False and example["min_width"] == 155
    controller.engine.check.assert_not_called()
    controller.sender.send.assert_not_called()
