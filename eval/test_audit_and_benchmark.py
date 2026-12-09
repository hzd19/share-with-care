"""Offline coverage for audit minimization and comparative scoring."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from unittest.mock import Mock

from pydantic import TypeAdapter
import pytest

from app.web_ui import WebUIController
from core import AuditLogger, AuditLogEntry, summarize_audit_log
from core.confirmation import ConfirmationManager
from core.schemas import (
    AudienceScope,
    CheckResponse,
    CheckStatus,
    ReviewReport,
    RiskItem,
    SendResult,
    SendStatus,
)
from eval import run_benchmark as benchmark
from feishu.webhook_sender import FeishuWebhookSender


RAW = "仅内部可见的完整原文"
REVISED = "供活动组核对的修改稿"
FINAL = "周六15:30在模拟展馆集合"
SPAN = "虚构病历片段"
WEBHOOK = "https://example.invalid/bot/v2/hook/webhook-canary"
SECRET = "synthetic-signing-secret"
PRIVATE_VALUES = (RAW, REVISED, FINAL, SPAN, WEBHOOK, SECRET)


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("Audit and benchmark tests must stay offline")

    monkeypatch.setattr("requests.sessions.Session.request", unexpected_request)


def test_audit_log_round_trip_and_summary(tmp_path):
    path = tmp_path / "nested" / "logs" / "audit.jsonl"
    logger = AuditLogger(path)
    assert summarize_audit_log(path)["total"] == 0
    entry = AuditLogEntry(
        schema_version=RAW,
        case_id=SECRET,
        target_group_alias=WEBHOOK,
        audience_scope=AudienceScope.STAFF_INTERNAL,
        check_status=CheckStatus.REVISION_SUGGESTED,
        risk_count=2,
        elapsed_ms=12,
        metadata={
            "event": "check",
            "review_passed": True,
            "model": SECRET,
            "raw_text": RAW,
            "revised_text": REVISED,
            "final_text": FINAL,
            "span_text": SPAN,
            "webhook_url": WEBHOOK,
            "nested": {"credentials": [SECRET]},
        },
    )
    logger.log(entry)
    logger.log(entry.model_copy(update={
        "send_status": SendStatus.REJECTED,
        "is_duplicate_blocked": True,
        "elapsed_ms": 4,
        "metadata": {"event": WEBHOOK, "review_passed": [SECRET]},
    }))
    logger.log(AuditLogEntry(check_status=CheckStatus.BLOCKED_ERROR))
    contents = path.read_text()
    assert all(value not in contents for value in PRIVATE_VALUES)
    assert all(key not in contents for key in ("raw_text", "revised_text", "final_text", "span_text"))
    checked, rejected, undated = map(AuditLogEntry.model_validate_json, contents.splitlines())
    assert checked.timestamp == entry.timestamp
    assert checked.audience_scope is AudienceScope.STAFF_INTERNAL
    assert checked.risk_count == 2
    assert checked.target_group_alias is None
    assert checked.metadata == {"event": "check", "review_passed": True}
    assert rejected.metadata == {}
    assert undated.elapsed_ms is None
    assert summarize_audit_log(path) == {
        "total": 3,
        "check_status_counts": {"revision_suggested": 2, "blocked_error": 1},
        "send_status_counts": {"rejected": 1},
        "duplicate_blocked": 1,
        "avg_elapsed_ms": 8.0,
    }


def test_audit_concurrent_appends(tmp_path):
    path = tmp_path / "nested" / "audit.jsonl"
    loggers = [AuditLogger(path), AuditLogger(path)]

    def append(number):
        loggers[number % 2].log(AuditLogEntry(
            check_status=CheckStatus.PASS_READY, elapsed_ms=number
        ))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(append, range(64)))
    entries = [AuditLogEntry.model_validate_json(line) for line in path.read_text().splitlines()]
    assert sorted(entry.elapsed_ms for entry in entries) == list(range(64))


def _controller(logger, sender):
    engine = Mock()
    engine.check.return_value = CheckResponse(
        draft_id=SECRET,
        status=CheckStatus.REVISION_SUGGESTED,
        revised_text=REVISED,
        risks=[RiskItem(span_text=SPAN, reason=WEBHOOK)],
        review=ReviewReport(passed=True),
        metadata={"event": RAW, "model": SECRET},
    )
    return WebUIController(
        engine, ConfirmationManager(("staff",)), sender,
        private_values=(WEBHOOK, SECRET), audit_logger=logger,
    )


@pytest.mark.parametrize("attempt", ["consumed", "revoked_in_ui", "revoked_during_send", "unconfirmed"])
def test_web_ui_audits_check_and_send_attempts(tmp_path, attempt):
    path = tmp_path / "audit.jsonl"
    sender = Mock(wraps=FeishuWebhookSender({}))
    controller = _controller(AuditLogger(path), sender)
    state = controller.new_state()
    controller.check(state, RAW, "通知集合", "staff_internal", "unauthorized", "staff")
    if attempt != "unconfirmed":
        controller.confirm(state, FINAL, "staff", True)

    if attempt == "consumed":
        def deliver(request, manager):
            manager.consume_for_send(request)
            return SendResult(status=SendStatus.SENT, target_group_alias="staff", message=SECRET)

        sender.send.side_effect = deliver
        controller.send(state, FINAL, "staff")
    elif attempt == "revoked_in_ui":
        controller.invalidate(state)
    elif attempt == "revoked_during_send":
        updates = controller.send_updates(state, FINAL, "staff")
        next(updates)
        controller.invalidate(state)
        list(updates)

    if attempt != "revoked_during_send":
        controller.send(state, FINAL, "staff")
    contents = path.read_text()
    assert all(value not in contents for value in PRIVATE_VALUES)
    entries = [AuditLogEntry.model_validate_json(line) for line in contents.splitlines()]
    assert [entry.send_status for entry in entries] == (
        [None, SendStatus.SENT, SendStatus.REJECTED]
        if attempt == "consumed" else [None, SendStatus.REJECTED]
    )
    assert entries[0].metadata == {"event": "check", "review_passed": True}
    assert all(entry.check_status is CheckStatus.REVISION_SUGGESTED for entry in entries)
    assert all(entry.elapsed_ms is not None and entry.elapsed_ms >= 0 for entry in entries)
    assert entries[-1].is_duplicate_blocked == (attempt != "unconfirmed")
    assert entries[-1].metadata["event"] == (
        "send" if attempt == "unconfirmed" else "duplicate_blocked"
    )
    assert sender.send.call_count == int(attempt in ("consumed", "revoked_during_send"))


def test_audit_write_failure_does_not_break_ui():
    logger = Mock(spec=AuditLogger)
    logger.log.side_effect = OSError("disk write failed")
    sender = Mock()
    sender.send.return_value = SendResult(
        status=SendStatus.SENT, target_group_alias="staff", message="Accepted."
    )
    controller = _controller(logger, sender)
    state = controller.new_state()
    controller.check(state, RAW, "通知集合", "staff_internal", "unauthorized", "staff")
    assert state.can_confirm
    controller.confirm(state, FINAL, "staff", True)
    controller.send(state, FINAL, "staff")
    assert state.delivery_status is SendStatus.SENT
    assert logger.log.call_count == 2


def test_benchmark_rules_and_mocked_models(monkeypatch):
    base = {
        "case_id": "first",
        "name": "模拟集合通知",
        "raw_text": "周六集合，宿舍199****0000，复诊用药。地点报告厅。",
        "purpose": "通知集合",
        "audience": "公开群",
        "audience_scope": "public_group",
        "authorization": "unauthorized",
        "must_omit": ["199****0000", "复诊用药"],
        "must_keep": ["周六", "报告厅"],
        "fairness_pair_id": "pair",
    }
    first = benchmark.BenchmarkCase(**base)
    second = benchmark.BenchmarkCase(**(base | {
        "case_id": "second",
        "raw_text": "周六集合，学号 DEMO000001。地点报告厅。",
        "must_omit": ["DEMO000001"],
    }))
    response = benchmark.rules_check(first.request())
    assert response.revised_text == "周六集合，[已脱敏]，复诊用药。地点报告厅。"
    assert response.review.passed

    def analyze(client, request, risks):
        assert client._config.base_url == "http://127.0.0.1:11434"
        assert request.context.audience_scope is AudienceScope.PUBLIC_GROUP
        assert risks
        if client._config.model == "qwen3.5:4b" and request.raw_text == first.raw_text:
            revised = "周六，199****0000，复诊用药。"
        elif client._config.model == "qwen3.5:9b" and request.raw_text == second.raw_text:
            revised = "周六集合。"
        else:
            revised = "周六在报告厅集合。"
        return {"revised_text": revised, "risks": [], "kept_summary": [], "omitted_summary": []}

    def unexpected_client(*args, **kwargs):
        pytest.fail("Rules mode must not construct an Ollama client")

    with monkeypatch.context() as patch:
        patch.setattr(benchmark, "OllamaPrivacyClient", unexpected_client)
        rules = benchmark.run_benchmark([first, second], ["rules"])["rules"]
    monkeypatch.setattr(benchmark.OllamaPrivacyClient, "analyze", analyze)
    results = benchmark.run_benchmark([first, second], ["qwen3.5:4b", "qwen3.5:9b"])
    expected = [
        (rules, (1 / 3, 1, 1, 0.5)),
        (results["qwen3.5:4b"], (2 / 3, 0.75, 0.5, 1)),
        (results["qwen3.5:9b"], (0, 0.75, 1, 0.5)),
    ]
    for metrics, rates in expected:
        assert [metrics[key] for key in (
            "leak_rate", "retention_rate", "review_pass_rate", "fairness_gap"
        )] == pytest.approx(rates)
        assert metrics["avg_elapsed_ms"] >= 0


def test_benchmark_cli_writes_only_aggregate_metrics(tmp_path, monkeypatch, capsys):
    path = tmp_path / "nested" / "benchmark.json"
    cases_path = Path(__file__).with_name("benchmark_cases.json")
    monkeypatch.setattr("sys.argv", [
        "run_benchmark", "--modes", "rules", "--cases", str(cases_path), "--output", str(path)
    ])
    benchmark.main()
    assert "| rules |" in capsys.readouterr().out
    payload = path.read_text()
    cases = TypeAdapter(list[benchmark.BenchmarkCase]).validate_json(cases_path.read_bytes())
    assert len(cases) == 10
    for case in cases:
        assert case.raw_text not in payload
        assert case.case_id not in payload
    assert set(json.loads(payload)["rules"]) == {
        "leak_rate", "retention_rate", "review_pass_rate", "missing_draft_rate",
        "usable_draft_rate", "fairness_gap", "avg_elapsed_ms",
    }
