"""V1 forwarding safety checks with mocked Feishu delivery."""

import base64
from datetime import timedelta
import hmac
from unittest.mock import Mock

from pydantic import ValidationError
import pytest
import requests

from core.confirmation import ConfirmationError, ConfirmationManager
from core.schemas import (
    ActionDecision,
    AudienceScope,
    CheckResponse,
    CheckStatus,
    ConfirmRequest,
    ReviewReport,
    RiskItem,
    SendRequest,
    SendStatus,
)
from feishu import FeishuWebhookSender, load_feishu_groups_from_env

STAFF_URL = "https://staff.example.invalid/webhook"
PUBLIC_URL = "https://public.example.invalid/webhook"
STAFF_SECRET = "test-staff-secret"
PUBLIC_SECRET = "test-public-secret"
FINAL_TEXT = "Meet in the main lobby at 10 am."


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> Mock:
    response = Mock(spec=requests.Response, status_code=200)
    response.json.return_value = {"code": 0}
    mock = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", mock)
    return mock


@pytest.fixture
def delivery(
    monkeypatch: pytest.MonkeyPatch, post: Mock
) -> tuple[ConfirmationManager, FeishuWebhookSender]:
    monkeypatch.setenv("FEISHU_WEBHOOK_STAFF", STAFF_URL)
    monkeypatch.setenv("FEISHU_SECRET_STAFF", STAFF_SECRET)
    monkeypatch.setenv("FEISHU_WEBHOOK_PUBLIC", PUBLIC_URL)
    monkeypatch.setenv("FEISHU_SECRET_PUBLIC", PUBLIC_SECRET)
    groups = load_feishu_groups_from_env()
    return ConfirmationManager(groups), FeishuWebhookSender(groups)


def confirmation_request(draft_id: str, alias: str = "staff") -> ConfirmRequest:
    return ConfirmRequest(
        draft_id=draft_id,
        final_text=FINAL_TEXT,
        target_group_alias=alias,
        user_acknowledged=True,
    )


def confirmed_send(manager: ConfirmationManager, alias: str = "staff") -> SendRequest:
    draft = CheckResponse(status=CheckStatus.PASS_READY, revised_text=FINAL_TEXT)
    manager.register_draft(draft)
    token = manager.confirm(confirmation_request(draft.draft_id, alias))
    return SendRequest(
        token_id=token.token_id, final_text=FINAL_TEXT, target_group_alias=alias
    )


def test_confirmed_send_has_feishu_signature(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender],
    post: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, sender = delivery
    timestamp = "1760000000"
    monkeypatch.setattr("feishu.webhook_sender.time.time", lambda: int(timestamp))

    result = sender.send(confirmed_send(manager), manager)

    assert result.status is SendStatus.SENT
    assert result.platform_code == 0
    signature = base64.b64encode(
        hmac.digest(f"{timestamp}\n{STAFF_SECRET}".encode("utf-8"), b"", "sha256")
    ).decode("ascii")
    post.assert_called_once_with(
        STAFF_URL,
        json={
            "timestamp": timestamp,
            "sign": signature,
            "msg_type": "text",
            "content": {"text": FINAL_TEXT},
        },
        timeout=10,
        allow_redirects=False,
    )


def test_unconfirmed_and_ineligible_drafts_are_rejected(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender], post: Mock
) -> None:
    manager, sender = delivery
    draft = CheckResponse(status=CheckStatus.PASS_READY)
    manager.register_draft(draft)
    request = confirmation_request(draft.draft_id)
    with pytest.raises(ConfirmationError):
        manager.confirm(request.model_copy(update={"user_acknowledged": False}))
    for ineligible in (
        CheckResponse(status=CheckStatus.NEEDS_CLARIFICATION),
        CheckResponse(status=CheckStatus.BLOCKED_ERROR),
        CheckResponse(status=CheckStatus.REVISION_SUGGESTED, review=ReviewReport(passed=False)),
    ):
        manager.register_draft(ineligible)
        with pytest.raises(ConfirmationError):
            manager.confirm(confirmation_request(ineligible.draft_id))

    unconfirmed = SendRequest(
        token_id="unissued", final_text=FINAL_TEXT, target_group_alias="staff"
    )
    assert sender.send(unconfirmed, manager).status is SendStatus.REJECTED
    expired_manager = ConfirmationManager({"staff"}, token_ttl=timedelta())
    expired = confirmed_send(expired_manager)
    assert sender.send(expired, expired_manager).status is SendStatus.REJECTED
    post.assert_not_called()


def test_edits_switches_and_reconfirmation_invalidate_prior_tokens(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender], post: Mock
) -> None:
    manager, sender = delivery
    for change in ({"final_text": "Edited text"}, {"target_group_alias": "public"}):
        original = confirmed_send(manager)
        assert sender.send(original.model_copy(update=change), manager).status is SendStatus.REJECTED
        assert sender.send(original, manager).status is SendStatus.REJECTED

    draft = CheckResponse(
        status=CheckStatus.REVISION_SUGGESTED, review=ReviewReport(passed=True)
    )
    manager.register_draft(draft)
    request = confirmation_request(draft.draft_id)
    old_token = manager.confirm(request)
    manager.confirm(request)
    replaced = SendRequest(
        token_id=old_token.token_id, final_text=FINAL_TEXT, target_group_alias="staff"
    )
    assert sender.send(replaced, manager).status is SendStatus.REJECTED
    post.assert_not_called()


def test_revision_requires_passing_review(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender], post: Mock
) -> None:
    manager, _ = delivery
    draft = CheckResponse(status=CheckStatus.REVISION_SUGGESTED, review=None)
    manager.register_draft(draft)

    with pytest.raises(ConfirmationError):
        manager.confirm(confirmation_request(draft.draft_id))
    post.assert_not_called()


@pytest.mark.parametrize("identifier", ["13812345678", "学号：AB202612"])
def test_reinserted_pii_revokes_confirmation(delivery, post, identifier):
    manager, sender = delivery
    draft = CheckResponse(status=CheckStatus.PASS_READY, revised_text=FINAL_TEXT)
    manager.register_draft(draft)
    request = confirmation_request(draft.draft_id)
    token = manager.confirm(request)
    edited = request.model_copy(update={"final_text": f"{FINAL_TEXT} {identifier}"})

    with pytest.raises(ConfirmationError, match="最终稿仍包含未授权敏感信息，请修改后再确认"):
        manager.confirm(edited)

    original = SendRequest(token_id=token.token_id, final_text=FINAL_TEXT, target_group_alias="staff")
    assert sender.send(original, manager).status is SendStatus.REJECTED
    post.assert_not_called()


@pytest.mark.parametrize("scope", [AudienceScope.STAFF_INTERNAL, AudienceScope.COURSE_TEAM, AudienceScope.CUSTOM])
def test_nonpublic_draft_requires_recheck_for_public_group(delivery, post, scope):
    manager, _ = delivery
    draft = CheckResponse(status=CheckStatus.PASS_READY, revised_text=FINAL_TEXT)
    manager.register_draft(draft, checked_scope=scope)

    with pytest.raises(ConfirmationError, match="该草稿未按公开群受众检查，发送至公开群前请重新检查"):
        manager.confirm(confirmation_request(draft.draft_id, "public"))

    assert manager.confirm(confirmation_request(draft.draft_id, "staff")).target_group_alias == "staff"
    post.assert_not_called()


@pytest.mark.parametrize("revised_text", [FINAL_TEXT, f"{FINAL_TEXT} 微信 lin_private99"])
def test_model_flagged_wechat_id_blocks_confirmation(delivery, post, revised_text):
    manager, _ = delivery
    draft = CheckResponse(
        status=CheckStatus.REVISION_SUGGESTED,
        revised_text=revised_text,
        review=ReviewReport(passed=True),
        risks=[RiskItem(span_text="lin_private99", recommended_action=ActionDecision.OMIT,
                        reason="未经授权的微信号")],
    )
    manager.register_draft(draft)
    edited = confirmation_request(draft.draft_id).model_copy(
        update={"final_text": f"{FINAL_TEXT} 微信 lin_private99"}
    )

    with pytest.raises(ConfirmationError, match="最终稿仍包含未授权敏感信息，请修改后再确认"):
        manager.confirm(edited)
    post.assert_not_called()


def test_keep_span_omitted_from_revised_text_cannot_be_reinserted(delivery, post):
    manager, _ = delivery
    phone = "13812345678"
    draft = CheckResponse(
        status=CheckStatus.PASS_READY,
        revised_text=FINAL_TEXT,
        risks=[RiskItem(span_text=phone, recommended_action=ActionDecision.KEEP, reason="联系方式")],
    )
    manager.register_draft(draft)
    edited = confirmation_request(draft.draft_id).model_copy(update={"final_text": f"{FINAL_TEXT} {phone}"})

    with pytest.raises(ConfirmationError, match="最终稿仍包含未授权敏感信息，请修改后再确认"):
        manager.confirm(edited)
    post.assert_not_called()


def test_unacknowledged_edit_revokes_stale_token(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender], post: Mock
) -> None:
    manager, sender = delivery
    draft = CheckResponse(status=CheckStatus.PASS_READY)
    manager.register_draft(draft)
    request = confirmation_request(draft.draft_id)
    token = manager.confirm(request)

    edited = request.model_copy(
        update={"user_acknowledged": False, "final_text": "An edited draft"}
    )
    with pytest.raises(ConfirmationError, match="acknowledgement"):
        manager.confirm(edited)
    stale = SendRequest(
        token_id=token.token_id, final_text=FINAL_TEXT, target_group_alias="staff"
    )
    assert sender.send(stale, manager).status is SendStatus.REJECTED

    token = manager.confirm(request)
    assert manager.invalidate_draft(draft.draft_id, "User changed the target.") == 1
    assert manager.invalidate_draft(draft.draft_id) == 0
    stale = stale.model_copy(update={"token_id": token.token_id})
    assert sender.send(stale, manager).status is SendStatus.REJECTED
    post.assert_not_called()


def test_unknown_alias_and_raw_webhook_are_rejected(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender], post: Mock
) -> None:
    manager, sender = delivery
    draft = CheckResponse(status=CheckStatus.PASS_READY)
    manager.register_draft(draft)
    with pytest.raises(ConfirmationError):
        manager.confirm(confirmation_request(draft.draft_id, "unknown"))
    with pytest.raises(ValidationError):
        confirmation_request(draft.draft_id, STAFF_URL)

    for target in ("unknown", STAFF_URL):
        request = confirmed_send(manager).model_copy(update={"target_group_alias": target})
        result = sender.send(request, manager)
        assert result.status is SendStatus.REJECTED
        assert STAFF_URL not in result.model_dump_json()
    post.assert_not_called()


def test_transport_failure_is_unknown_and_duplicate_is_rejected(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender], post: Mock
) -> None:
    manager, sender = delivery
    for error_type in (requests.Timeout, requests.ConnectionError):
        post.reset_mock()
        request = confirmed_send(manager)

        def fail_post(*args: object, **kwargs: object) -> None:
            # A second click arrives while the first HTTP request is still in flight.
            assert sender.send(request, manager).status is SendStatus.REJECTED
            raise error_type(f"{STAFF_URL} {STAFF_SECRET}")

        post.side_effect = fail_post
        result = sender.send(request, manager)
        assert result.status is SendStatus.UNKNOWN
        assert result.human_verification_required
        assert STAFF_URL not in result.model_dump_json()
        assert STAFF_SECRET not in result.model_dump_json()
        assert sender.send(request, manager).status is SendStatus.REJECTED
        post.assert_called_once()


def test_response_distinguishes_unknown_delivery_from_definitive_failure(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender], post: Mock
) -> None:
    manager, sender = delivery
    response = post.return_value
    for http_status, body, expected in (
        (502, {"code": 1}, SendStatus.UNKNOWN),
        (503, {"code": 1}, SendStatus.UNKNOWN),
        (504, {"code": 1}, SendStatus.UNKNOWN),
        (200, ValueError("Malformed JSON"), SendStatus.UNKNOWN),
        (200, {}, SendStatus.UNKNOWN),
        (200, {"code": "0"}, SendStatus.UNKNOWN),
        (400, {}, SendStatus.FAILED),
        (200, {"code": 1}, SendStatus.FAILED),
    ):
        post.reset_mock()
        response.status_code = http_status
        response.json.side_effect = body if isinstance(body, ValueError) else None
        response.json.return_value = body

        result = sender.send(confirmed_send(manager), manager)

        assert result.status is expected
        assert result.human_verification_required is (expected is SendStatus.UNKNOWN)
        post.assert_called_once()


def test_staff_and_public_use_distinct_webhooks(
    delivery: tuple[ConfirmationManager, FeishuWebhookSender], post: Mock
) -> None:
    manager, sender = delivery
    for alias, url, secret in (
        ("staff", STAFF_URL, STAFF_SECRET),
        ("public", PUBLIC_URL, PUBLIC_SECRET),
    ):
        result = sender.send(confirmed_send(manager, alias), manager)
        assert result.status is SendStatus.SENT
        assert result.target_group_alias == alias
        assert post.call_args.args == (url,)
        payload = post.call_args.kwargs["json"]
        signing_key = f"{payload['timestamp']}\n{secret}".encode("utf-8")
        assert base64.b64decode(payload["sign"]) == hmac.digest(signing_key, b"", "sha256")
    assert post.call_count == 2
