import json
from typing import Any
from unittest.mock import Mock

import pytest
import requests

from core import (
    ActionDecision,
    AudienceScope,
    AuthorizationStatus,
    CheckRequest,
    CheckStatus,
    ConfirmRequest,
    OllamaConfig,
    OllamaPrivacyClient,
    PrivacyEngine,
    ShareContext,
    compute_text_hash,
    load_ollama_config_from_env,
    scan_residual_risks,
    scan_text,
)
from core.confirmation import ConfirmationError, ConfirmationManager
from core.llm_client import LLMClientError


PHONE = "13812345678"
RAW_TEXT = f"12月6日14:30集合，联系{PHONE}。"
REVISED_TEXT = "12月6日14:30集合。"


def _request(raw_text: str = RAW_TEXT) -> CheckRequest:
    return CheckRequest(
        raw_text=raw_text,
        context=ShareContext(
            purpose="通知集合",
            audience_scope=AudienceScope.COURSE_TEAM,
            authorization=AuthorizationStatus.UNAUTHORIZED,
        ),
    )


def _phone_risk(action: str) -> dict[str, str]:
    return {
        "span_text": PHONE,
        "category": "direct_identifier",
        "severity": "high",
        "recommended_action": action,
        "reason": "根据群内通知的需要处理联系方式。",
    }


def _result(revised_text: str, *risks: dict[str, str]) -> dict[str, Any]:
    return {
        "risks": list(risks),
        "revised_text": revised_text,
        "kept_summary": ["集合安排"],
        "omitted_summary": [],
    }


@pytest.fixture
def post(monkeypatch: pytest.MonkeyPatch) -> Mock:
    callback = Mock()
    monkeypatch.setattr("core.llm_client.requests.post", callback)
    return callback


def _respond(post: Mock, content: str, status_code: int = 200) -> None:
    response = requests.Response()
    response.status_code = status_code
    response._content = json.dumps({"message": {"content": content}}).encode()
    post.return_value = response


def _stage_responses(post: Mock, *contents: dict[str, Any]) -> None:
    responses = []
    for content in contents:
        _respond(post, json.dumps(content))
        responses.append(post.return_value)
    post.side_effect = responses


def test_ollama_config_loads_dotenv_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    load = Mock()
    monkeypatch.setattr("core.llm_client.load_dotenv", load)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_STAGED", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.delenv("OLLAMA_REQUEST_TIMEOUT", raising=False)
    monkeypatch.delenv("OLLAMA_AGENT_V1", raising=False)
    monkeypatch.delenv("OLLAMA_AGENT_V2", raising=False)
    assert load_ollama_config_from_env() == OllamaConfig()
    load.assert_called_once_with()

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:12345")
    monkeypatch.setenv("OLLAMA_MODEL", "test-model")
    monkeypatch.setenv("OLLAMA_STAGED", "true")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("OLLAMA_REQUEST_TIMEOUT", "120")
    monkeypatch.setenv("OLLAMA_AGENT_V1", "1")
    assert load_ollama_config_from_env() == OllamaConfig(
        "http://localhost:12345", "test-model", staged=True, num_ctx=4096, request_timeout=120, agent_v1=True
    )
    monkeypatch.setenv("OLLAMA_AGENT_V2", "1")
    assert load_ollama_config_from_env().agent_v2 is True


@pytest.mark.parametrize("base_url", [
    "https://ollama.example.invalid:11434",
    "ftp://localhost:11434",
    "http://[::1",
])
def test_ollama_rejects_invalid_env_url_without_http(monkeypatch, post, base_url):
    monkeypatch.setenv("OLLAMA_BASE_URL", base_url)
    client = OllamaPrivacyClient()

    with pytest.raises(LLMClientError, match="Ollama 仅允许连接本机回环地址"):
        client.analyze(_request(), [])
    assert PrivacyEngine(client).check(_request()).status is CheckStatus.BLOCKED_ERROR
    post.assert_not_called()


@pytest.mark.parametrize(("base_url", "endpoint"), [
    ("  HTTP://LOCALHOST:11434/  ", "http://localhost:11434/api/chat"),
    ("https://[::1]:11434", "https://[::1]:11434/api/chat"),
])
def test_ollama_loopback_bypasses_environment_proxies(monkeypatch, base_url, endpoint):
    monkeypatch.setenv("http_proxy", "http://proxy.example.invalid:9000")
    monkeypatch.setenv("https_proxy", "http://proxy.example.invalid:9000")
    adapter_send = Mock()
    _respond(adapter_send, json.dumps(_result(REVISED_TEXT)))
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", adapter_send)

    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(base_url))).check(_request())

    assert result.status is CheckStatus.REVISION_SUGGESTED
    adapter_send.assert_called_once()
    assert adapter_send.call_args.args[0].url == endpoint
    assert requests.utils.select_proxy(endpoint, adapter_send.call_args.kwargs["proxies"]) is None


@pytest.mark.parametrize(
    ("context", "question_topics"),
    [
        (ShareContext(), ["目的", "受众"]),
        (ShareContext(purpose=" ", audience_scope=AudienceScope.COURSE_TEAM), ["目的"]),
        (ShareContext(purpose="通知集合", audience=" "), ["受众"]),
    ],
)
def test_clarification_does_not_call_llm(context: ShareContext, question_topics: list[str]) -> None:
    client = Mock()
    result = PrivacyEngine(client).check(CheckRequest(raw_text=RAW_TEXT, context=context))

    assert result.status is CheckStatus.NEEDS_CLARIFICATION
    assert len(result.clarification_questions) == len(question_topics)
    assert all(
        topic in question for topic, question in zip(question_topics, result.clarification_questions)
    )
    client.analyze.assert_not_called()


def test_rule_scan_returns_exact_ordered_spans() -> None:
    spans = [
        PHONE,
        "139****1234",
        "11010519491231002X",
        "学号： ST_202601",
        "student+test@example.edu.cn",
        "宿舍：A栋305",
        "紫荆5号楼321室",
        "南区2号楼401室",
    ]
    text = "📢" + "，".join(spans) + "。订单2138123456789"
    risks = scan_text(text)

    assert [risk.span_text for risk in risks] == spans
    for risk in risks:
        assert risk.start_idx == text.index(risk.span_text)
        assert risk.end_idx == risk.start_idx + len(risk.span_text)
        assert text[risk.start_idx : risk.end_idx] == risk.span_text
        assert risk.source == "rule"

    reviewed = scan_residual_risks(text, allowed_spans={PHONE})
    assert [risk.span_text for risk in reviewed] == spans[1:]
    assert all(risk.source == "review" for risk in reviewed)


@pytest.mark.parametrize(
    ("text", "spans"),
    [
        ("wxid_abc12345", ["wxid_abc12345"]),
        ("WX_demo_stipend_07", ["WX_demo_stipend_07"]),
        ("私人微信是 wx_demo_stipend_07", ["微信是 wx_demo_stipend_07"]),
        ("微信号：alice_99", ["微信号：alice_99"]),
        ("微信为 zhangsan_99", ["微信为 zhangsan_99"]),
        ("WeChat alice2025", ["WeChat alice2025"]),
        ("WeChat: alice", ["WeChat: alice"]),
        ("微信 Excel", []),
        ("WeChat Group", []),
    ],
)
def test_rule_scan_wechat_ids(text: str, spans: list[str]) -> None:
    assert [risk.span_text for risk in scan_text(text)] == spans


def test_revision_parses_thinking_and_fenced_json(post: Mock) -> None:
    request = _request(RAW_TEXT + " 学号：AB202612")
    body = _result(REVISED_TEXT, _phone_risk("omit"))
    body["omitted_summary"] = ["手机号", "学号"]
    _respond(post, f"<think>分析\n过程</think>\n```json\n{json.dumps(body)}\n```")
    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig())).check(request)

    assert result.status is CheckStatus.REVISION_SUGGESTED
    assert result.revised_text == REVISED_TEXT
    assert result.draft_content_hash == compute_text_hash(REVISED_TEXT)
    assert result.kept_summary == ["集合安排"]
    assert result.omitted_summary == ["手机号", "学号"]
    assert [(risk.span_text, risk.source) for risk in result.risks] == [
        (PHONE, "llm"),
        ("学号：AB202612", "rule"),
    ]
    assert result.risks[0].start_idx == request.raw_text.index(PHONE)
    assert result.review is not None and result.review.passed
    assert result.review.info_loss_warnings == []

    post.assert_called_once()
    assert post.call_args.args == ("http://127.0.0.1:11434/api/chat",)
    kwargs = post.call_args.kwargs
    assert kwargs["timeout"] == 60
    assert kwargs["allow_redirects"] is False
    payload = kwargs["json"]
    assert payload["model"] == "qwen3.5:4b"
    assert payload["stream"] is payload["think"] is False
    assert payload["format"] == "json"
    assert payload["options"] == {"temperature": 0.1}
    context = json.loads(payload["messages"][1]["content"])
    assert context["purpose"] == request.context.purpose
    assert context["audience"] == request.context.audience
    assert context["audience_scope"] == "course_team"
    assert context["authorization"] == "unauthorized"
    assert context["raw_text"] == request.raw_text
    assert [risk["span_text"] for risk in context["rule_risks"]] == [PHONE, "学号：AB202612"]


def test_residual_pii_prevents_confirmation(post: Mock) -> None:
    _respond(post, json.dumps(_result(RAW_TEXT)))
    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig())).check(_request())

    assert result.status is CheckStatus.REVISION_SUGGESTED
    assert result.review is not None and not result.review.passed
    assert [risk.span_text for risk in result.review.residual_risks] == [PHONE]
    assert result.review.residual_risks[0].start_idx == RAW_TEXT.index(PHONE)
    manager = ConfirmationManager({"course"})
    manager.register_draft(result)
    with pytest.raises(ConfirmationError, match="did not pass review"):
        manager.confirm(
            ConfirmRequest(
                draft_id=result.draft_id,
                final_text=RAW_TEXT,
                target_group_alias="course",
                user_acknowledged=True,
            )
        )


def test_keep_allows_original_span_to_pass_review(post: Mock) -> None:
    _respond(post, json.dumps(_result(RAW_TEXT, _phone_risk("keep"))))
    request = _request()
    request.context.authorization = AuthorizationStatus.AUTHORIZED
    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig())).check(request)

    assert result.status is CheckStatus.PASS_READY
    assert result.review is not None and result.review.passed
    assert result.risks[0].recommended_action is ActionDecision.KEEP
    assert result.draft_content_hash == compute_text_hash(RAW_TEXT)
    manager = ConfirmationManager({"course"})
    manager.register_draft(result)
    token = manager.confirm(ConfirmRequest(
        draft_id=result.draft_id,
        final_text=RAW_TEXT + "请准时。",
        target_group_alias="course",
        user_acknowledged=True,
    ))
    assert token.matches(RAW_TEXT + "请准时。", "course")


@pytest.mark.parametrize(
    ("revised_text", "warning_topics"),
    [("集合。", ["日期或时间"]), ("  ", ["为空", "日期或时间"])],
)
def test_over_deletion_warns_without_failing_privacy_review(
    post: Mock, revised_text: str, warning_topics: list[str]
) -> None:
    _respond(post, json.dumps(_result(revised_text)))
    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig())).check(_request())

    assert result.status is CheckStatus.REVISION_SUGGESTED
    assert result.review is not None and result.review.passed
    assert result.draft_content_hash == compute_text_hash(revised_text)
    assert len(result.review.info_loss_warnings) == len(warning_topics)
    assert all(
        topic in warning for topic, warning in zip(warning_topics, result.review.info_loss_warnings)
    )


@pytest.mark.parametrize(
    "failure", ["network", "timeout", "http", "redirect", "bad_json", "bad_schema", "bad_risk"]
)
def test_ollama_error_fails_closed(
    post: Mock, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    if failure == "network":
        post.side_effect = requests.ConnectionError(RAW_TEXT)
    elif failure == "timeout":
        post.side_effect = requests.Timeout(RAW_TEXT)
    elif failure in {"http", "redirect"}:
        _respond(post, json.dumps(_result(RAW_TEXT)), 503 if failure == "http" else 307)
    else:
        content = {
            "bad_json": RAW_TEXT,
            "bad_schema": json.dumps({"revised_text": RAW_TEXT}),
            "bad_risk": json.dumps(_result(RAW_TEXT, _phone_risk("unknown"))),
        }[failure]
        _respond(post, content)
    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig())).check(_request())

    post.assert_called_once()
    assert result.status is CheckStatus.BLOCKED_ERROR
    assert result.revised_text is result.review is result.draft_content_hash is None
    assert result.error_message and RAW_TEXT not in result.error_message
    assert RAW_TEXT not in caplog.text


def test_staged_review_recovers_a_missed_fact_and_binds_the_checked_text(post: Mock) -> None:
    original = "周五开项目会。同学刚做完手术，不能出席。"
    revised = "周五开项目会。一位同学不能出席。"
    finding = {
        "span_text": "刚做完 手术",
        "original_span": "刚做完 手术",
        "category": "sensitive_attribute",
        "severity": "high",
        "recommended_action": "omit",
        "reason": "分享会议安排无需披露他人的病情。",
    }
    _stage_responses(
        post,
        {"risks": [], "keep_spans": ["周五开项目会"]},
        {"residual_risks": [finding], "info_loss_warnings": []},
        {"revised_text": revised, "kept_summary": ["会议安排"], "omitted_summary": ["健康信息"]},
        {"residual_risks": [], "info_loss_warnings": []},
    )
    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(staged=True, num_ctx=4096))).check(
        _request(original)
    )
    assert result.status is CheckStatus.REVISION_SUGGESTED
    assert result.revised_text == revised
    assert result.review is not None and result.review.semantic_checked and result.review.passed
    assert [risk.span_text for risk in result.risks] == ["刚做完手术"]
    assert post.call_count == 4
    first_review = post.call_args_list[1].kwargs["json"]
    assert first_review["options"]["num_ctx"] == 4096
    assert json.loads(first_review["messages"][1]["content"])["revised_text"] == original

    manager = ConfirmationManager({"course"})
    manager.register_draft(result)
    confirmation = ConfirmRequest(
        draft_id=result.draft_id, final_text=revised,
        target_group_alias="course", user_acknowledged=True,
    )
    token = manager.confirm(confirmation)
    assert token.matches(revised, "course")
    with pytest.raises(ConfirmationError, match="重新检查最终稿"):
        manager.confirm(confirmation.model_copy(update={"final_text": revised + "请准时。"}))


def test_staged_review_blocks_persistent_loss_of_required_information(post: Mock) -> None:
    assessment = {
        "risks": [{**_phone_risk("omit"), "span_text": "138 1234 5678"}],
        "keep_spans": ["12月6日14:30"],
    }
    incomplete = {"revised_text": "请集合。", "kept_summary": [], "omitted_summary": ["电话"]}
    warning = {"residual_risks": [], "info_loss_warnings": ["缺少集合日期和时刻。"]}
    _stage_responses(post, assessment, incomplete, warning, incomplete, warning)
    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(staged=True))).check(_request())
    assert post.call_count == 5
    assert result.review is not None and not result.review.passed
    assert result.risks[0].span_text == PHONE
    assert "缺少集合日期和时刻。" in result.review.info_loss_warnings


def test_staged_keeps_safe_original_then_reviews_it(post: Mock) -> None:
    original = "周五下午三点开会。"
    _stage_responses(
        post, {"risks": [], "keep_spans": [original]}, {"residual_risks": [], "info_loss_warnings": []}
    )
    result = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(staged=True))).check(_request(original))
    assert post.call_count == 2
    assert result.status is CheckStatus.PASS_READY and result.revised_text == original
    assert result.review is not None and result.review.passed


def test_v1_preserves_unselected_text_and_repairs_a_missed_rule(post: Mock) -> None:
    request = _request(RAW_TEXT + "原值班员因在青禾医院复诊请假。")
    risk = {
        **_phone_risk("omit"),
        "span_text": "原值班员因在青禾医院 复诊请假。",
        "category": "sensitive_attribute",
    }
    _respond(post, json.dumps({"risks": [risk]}))
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v1=True))).check(request)

    assert response.revised_text == RAW_TEXT.replace(PHONE, "[已隐去]")
    assert response.review is not None and response.review.passed
    assert {risk.source for risk in response.risks} == {"llm", "rule"}
    assert post.call_count == 1
    assert post.call_args.kwargs["json"]["options"]["num_predict"] == 640


@pytest.mark.parametrize("authorized", [True, False])
def test_v1_only_honors_keep_for_authorized_rule_matches(post: Mock, authorized: bool) -> None:
    request = _request()
    request.context.authorization = AuthorizationStatus.AUTHORIZED if authorized else AuthorizationStatus.UNKNOWN
    _respond(post, json.dumps({"risks": [_phone_risk("keep")]}))
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v1=True))).check(request)

    assert (PHONE in response.revised_text) is authorized
    assert response.review is not None and response.review.passed


@pytest.mark.parametrize(("quoted", "keeps_value"), [("DEMO202601", True), ("学号", False)])
def test_v1_keep_decision_has_to_cover_the_full_identifier(post: Mock, quoted: str, keeps_value: bool) -> None:
    request = _request("周五交接器材，登记使用学号 DEMO202601。")
    request.context.authorization = AuthorizationStatus.AUTHORIZED
    _respond(post, json.dumps({"risks": [{**_phone_risk("keep"), "span_text": quoted}]}))
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v1=True))).check(request)

    assert ("DEMO202601" in response.revised_text) is keeps_value
    assert response.review is not None and response.review.passed


def test_v1_holds_a_draft_with_an_unanchored_privacy_claim(post: Mock) -> None:
    _respond(post, json.dumps({"risks": [{**_phone_risk("omit"), "span_text": "原文以外的号码"}]}))
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v1=True))).check(
        _request("周五15:00在报告厅集合。")
    )
    assert response.revised_text == "周五15:00在报告厅集合。"
    assert response.review is not None and not response.review.passed
    assert "无法在原文定位" in response.review.info_loss_warnings[0]


def test_v2_retries_truncated_plan_and_keeps_adjacent_work(post: Mock) -> None:
    _respond(post, '{"redact": [')
    truncated = post.return_value
    truncated._content = b'{"done":true,"done_reason":"length","message":{"content":"{}"}}'
    _respond(post, json.dumps({
        "redact": [{"clause": 1, "text": "她下午去医院复诊", "category": "sensitive_attribute"}],
        "preserve": [{"clause": 2, "text": "周四 18:30 乙组负责灯光"}],
        "authorized_fields": [],
    }))
    post.side_effect = [truncated, post.return_value]
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v2=True))).check(
        _request("她下午去医院复诊，周四18:30乙组负责灯光。")
    )

    assert response.revised_text == "周四18:30乙组负责灯光。"
    assert response.review is not None and response.review.passed
    limits = [call.kwargs["json"]["options"]["num_predict"] for call in post.call_args_list]
    assert len(limits) == 2 and limits[1] > limits[0]


def test_v2_retries_when_redaction_overlaps_a_preserved_fragment(post: Mock) -> None:
    redaction = {"clause": 1, "text": "原负责人复诊后改由乙组接手", "category": "sensitive_attribute"}
    protected = {"clause": 1, "text": "改由乙组接手"}
    _stage_responses(
        post,
        {"redact": [redaction], "preserve": [protected], "authorized_fields": []},
        {
            "redact": [{**redaction, "text": "原负责人复诊后"}],
            "preserve": [protected],
            "authorized_fields": [],
        },
    )
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v2=True))).check(
        _request("原负责人复诊后改由乙组接手。周五开会。")
    )

    assert response.revised_text == "改由乙组接手。周五开会。"
    assert response.review is not None and response.review.passed
    retry = json.loads(post.call_args.kwargs["json"]["messages"][1]["content"])["retry"]
    assert "重叠" in retry[0]


@pytest.mark.parametrize("authorized", [True, False])
def test_v2_rule_exception_requires_authorization_and_applies_to_one_field(post: Mock, authorized: bool) -> None:
    email = "support@example.invalid"
    request = _request(f"官方邮箱{email}。私人电话{PHONE}。周五开会。")
    request.context.authorization = AuthorizationStatus.AUTHORIZED if authorized else AuthorizationStatus.UNAUTHORIZED
    plan = {
        "redact": [],
        "preserve": [{"clause": 1, "text": f"官方邮箱 {email}"}, {"clause": 3, "text": "周五开会"}],
        "authorized_fields": [{"clause": 2, "text": PHONE}],
    }
    if authorized:
        _stage_responses(post, {"allowed": [1]}, plan)
    else:
        _respond(post, json.dumps(plan))
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v2=True))).check(request)

    assert response.revised_text is not None
    assert (email in response.revised_text) is authorized
    assert PHONE not in response.revised_text
    assert "周五开会" in response.revised_text
    assert response.review is not None and response.review.passed


def test_v2_authorization_fallback_needs_complete_field_value(post: Mock) -> None:
    request = _request(f"登记用学号 DEMO123456。私人电话{PHONE}。")
    request.context.authorization = AuthorizationStatus.AUTHORIZED
    _respond(post, "{}", status_code=503)
    unavailable = post.return_value
    _respond(post, json.dumps({
        "redact": [{"clause": 2, "text": f"私人电话 {PHONE}", "category": "direct_identifier"}],
        "preserve": [{"clause": 1, "text": "DEMO123456"}],
        "authorized_fields": [{"clause": 1, "text": "DEMO123456"}, {"clause": 2, "text": "私人电话"}],
    }))
    post.side_effect = [unavailable, post.return_value]
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v2=True))).check(request)

    assert response.revised_text == "登记用学号 DEMO123456。"
    assert response.review is not None and response.review.passed
    assert post.call_count == 2


def test_v2_holds_an_authorized_field_with_a_conflicting_redaction(post: Mock) -> None:
    request = _request(f"私人电话{PHONE}。周五开会。")
    request.context.authorization = AuthorizationStatus.AUTHORIZED
    plan = {
        "redact": [{"clause": 1, "text": PHONE, "category": "direct_identifier"}],
        "preserve": [{"clause": 2, "text": "周五开会"}],
        "authorized_fields": [],
    }
    _stage_responses(post, {"allowed": [1]}, plan, plan)
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v2=True))).check(request)

    assert response.revised_text is not None and PHONE not in response.revised_text
    assert response.review is not None and not response.review.passed
    assert post.call_count == 3


def test_v2_accepts_a_preserved_phrase_joined_by_removing_private_text(post: Mock) -> None:
    private = f"（私人电话{PHONE}）"
    _respond(post, json.dumps({
        "redact": [{"clause": 1, "text": private, "category": "direct_identifier"}],
        "preserve": [{"clause": 1, "text": "交接卡在值班台"}],
        "authorized_fields": [],
    }))
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v2=True))).check(
        _request(f"交接卡在{private}值班台。")
    )

    assert response.revised_text == "交接卡在值班台。"
    assert response.review is not None and response.review.passed
    assert post.call_count == 1


def test_v2_retry_cannot_restore_a_detected_privacy_fragment(post: Mock) -> None:
    redaction = {"clause": 1, "text": "原负责人复诊后改由乙组接手", "category": "sensitive_attribute"}
    protected = {"clause": 1, "text": "改由乙组接手"}
    _stage_responses(
        post,
        {"redact": [redaction], "preserve": [protected], "authorized_fields": []},
        {"redact": [], "preserve": [protected], "authorized_fields": []},
    )
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v2=True))).check(
        _request("原负责人复诊后改由乙组接手。周五开会。")
    )

    assert response.revised_text == "周五开会。"
    assert response.review is not None and not response.review.passed


def test_v2_stops_after_two_model_failures(post: Mock) -> None:
    post.side_effect = requests.Timeout
    response = PrivacyEngine(OllamaPrivacyClient(OllamaConfig(agent_v2=True))).check(_request())

    assert post.call_count == 2
    assert response.status is CheckStatus.BLOCKED_ERROR
    assert response.revised_text is None
