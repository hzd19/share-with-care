"""Signed Feishu custom-bot delivery for configured group aliases."""

import base64
from collections.abc import Mapping
import hashlib
import hmac
import os
import time

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, SecretStr
import requests

from core.confirmation import ConfirmationError, ConfirmationManager
from core.schemas import SendRequest, SendResult, SendStatus


class FeishuWebhookConfig(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    webhook_url: SecretStr
    secret: SecretStr


def load_feishu_groups_from_env() -> dict[str, FeishuWebhookConfig]:
    load_dotenv()
    groups: dict[str, FeishuWebhookConfig] = {}
    for alias in ("staff", "public"):
        suffix = alias.upper()
        webhook_url = os.getenv(f"FEISHU_WEBHOOK_{suffix}")
        secret = os.getenv(f"FEISHU_SECRET_{suffix}")
        if webhook_url and secret:
            groups[alias] = FeishuWebhookConfig(
                webhook_url=SecretStr(webhook_url),
                secret=SecretStr(secret),
            )
    return groups


class FeishuWebhookSender:
    def __init__(self, groups: Mapping[str, FeishuWebhookConfig]) -> None:
        self._groups = dict(groups)

    def send(
        self, send_request: SendRequest, confirmation_manager: ConfirmationManager
    ) -> SendResult:
        send_request = send_request.model_copy()
        alias = send_request.target_group_alias
        group = self._groups.get(alias)
        try:
            confirmation_manager.consume_for_send(send_request)
        except ConfirmationError as error:
            return SendResult(
                status=SendStatus.REJECTED,
                target_group_alias=alias if group else "",
                human_verification_required=False,
                message=str(error),
            )
        if group is None:
            return SendResult(
                status=SendStatus.REJECTED,
                target_group_alias="",
                human_verification_required=False,
                message="The target group is not configured for delivery.",
            )

        timestamp = str(int(time.time()))
        string_to_sign = f"{timestamp}\n{group.secret.get_secret_value()}"
        signature = hmac.new(
            string_to_sign.encode("utf-8"), digestmod=hashlib.sha256
        ).digest()
        payload = {
            "timestamp": timestamp,
            "sign": base64.b64encode(signature).decode("ascii"),
            "msg_type": "text",
            "content": {"text": send_request.final_text},
        }
        result = SendResult(
            status=SendStatus.FAILED,
            target_group_alias=alias,
            human_verification_required=False,
            message="Feishu delivery failed.",
        )
        response: requests.Response | None
        try:
            response = requests.post(
                group.webhook_url.get_secret_value(),
                json=payload,
                timeout=10,
                allow_redirects=False,
            )
        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ):
            response = None
        except requests.RequestException:
            return result

        if response is not None and response.status_code not in (502, 503, 504):
            if not 200 <= response.status_code < 300:
                return result
            try:
                body = response.json()
            except ValueError:
                body = None
            code = body.get("code") if isinstance(body, dict) else None
            if type(code) is int:
                result.platform_code = code
                if code == 0:
                    result.status = SendStatus.SENT
                    result.human_verification_required = True
                    result.message = "Feishu accepted the message."
                return result
            if response.status_code != 200:
                return result

        result.status = SendStatus.UNKNOWN
        result.human_verification_required = True
        result.message = "Delivery is uncertain. Verify in the group before sending again."
        return result
