from importlib import import_module
from typing import Any

from feishu.webhook_sender import (
    FeishuWebhookConfig,
    FeishuWebhookSender,
    load_feishu_groups_from_env,
)

_BOT_EXPORTS = ("FeishuBotConfig", "FeishuBotService", "load_feishu_bot_config_from_env")
_CARD_EXPORTS = (
    "DATA_BOUNDARY_NOTE",
    "build_checking_card",
    "build_clarification_card",
    "build_error_card",
    "build_receipt_card",
    "build_result_card",
    "build_review_failed_card",
    "build_sending_card",
)

__all__ = [
    "FeishuWebhookConfig",
    "FeishuWebhookSender",
    "load_feishu_groups_from_env",
    *_BOT_EXPORTS,
    *_CARD_EXPORTS,
]


def __getattr__(name: str) -> Any:
    if name in _BOT_EXPORTS:
        return getattr(import_module(".bot_client", __name__), name)
    if name in _CARD_EXPORTS:
        return getattr(import_module(".card_builder", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
