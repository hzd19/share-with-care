"""In-memory confirmation guard for V1 forwarding."""

from collections.abc import Iterable
from datetime import timedelta
from threading import Lock

from core.rule_checker import scan_residual_risks
from core.schemas import (
    ActionDecision,
    AudienceScope,
    CheckResponse,
    CheckStatus,
    ConfirmRequest,
    ConfirmToken,
    SendRequest,
    compute_text_hash,
    utc_now,
)


class ConfirmationError(ValueError):
    """The draft or send request did not meet the confirmation requirements."""


class ConfirmationManager:
    def __init__(
        self,
        allowed_group_aliases: Iterable[str],
        token_ttl: timedelta = timedelta(minutes=5),
    ) -> None:
        self._allowed_group_aliases = frozenset(allowed_group_aliases)
        self._token_ttl = token_ttl
        self._drafts: dict[str, tuple[CheckResponse, AudienceScope | None]] = {}
        self._tokens: dict[str, ConfirmToken] = {}
        self._token_by_draft: dict[str, str] = {}
        self._lock = Lock()

    def _discard_token(self, draft_id: str) -> None:
        token_id = self._token_by_draft.pop(draft_id, None)
        if token_id is not None:
            del self._tokens[token_id]

    def register_draft(self, draft: CheckResponse, checked_scope: AudienceScope | None = None) -> None:
        snapshot = draft.model_copy(deep=True)
        with self._lock:
            self._drafts[snapshot.draft_id] = snapshot, checked_scope
            self._discard_token(snapshot.draft_id)

    def invalidate_draft(self, draft_id: str, reason: str = "Draft changed.") -> int:
        """Revoke the draft's active token and return the number revoked."""
        with self._lock:
            token_id = self._token_by_draft.get(draft_id)
            if token_id is None:
                return 0
            token = self._tokens[token_id]
            if token.invalidated_reason is not None or token.expires_at <= utc_now():
                return 0
            token.invalidated_reason = reason
            return 1

    def confirm(self, request: ConfirmRequest) -> ConfirmToken:
        draft_id = request.draft_id
        if request.user_acknowledged is not True:
            self.invalidate_draft(draft_id, "Acknowledgement was withdrawn.")
            raise ConfirmationError("Explicit acknowledgement is required.")
        alias = request.target_group_alias
        if alias not in self._allowed_group_aliases:
            self.invalidate_draft(draft_id, "The target group changed.")
            raise ConfirmationError("The target group is not allowed.")

        text_hash = compute_text_hash(request.final_text)
        with self._lock:
            self._discard_token(draft_id)
            registered = self._drafts.get(draft_id)
            if registered is None:
                raise ConfirmationError("The draft is not ready for confirmation.")
            draft, checked_scope = registered
            if alias == "public" and checked_scope is not None and checked_scope != AudienceScope.PUBLIC_GROUP:
                raise ConfirmationError("该草稿未按公开群受众检查，发送至公开群前请重新检查")
            if draft.status not in (
                CheckStatus.PASS_READY,
                CheckStatus.REVISION_SUGGESTED,
            ):
                raise ConfirmationError("The draft is not ready for confirmation.")
            review = draft.review
            if (review is None and draft.status is CheckStatus.REVISION_SUGGESTED) or (
                review is not None and not review.passed
            ):
                raise ConfirmationError("The draft did not pass review.")

            revised_text = draft.revised_text or ""
            if review is not None and review.semantic_checked and text_hash != draft.draft_content_hash:
                raise ConfirmationError("最终稿已修改，请点击左箭头重新检查最终稿")
            allowed_spans: set[str] = set()
            for risk in draft.risks:
                span = risk.span_text
                in_revision = span in revised_text
                if risk.recommended_action == ActionDecision.KEEP and in_revision:
                    allowed_spans.add(span)
                elif (
                    risk.recommended_action in {ActionDecision.OMIT, ActionDecision.MASK, ActionDecision.GENERALIZE}
                    and (not in_revision or len(span) >= 2)
                    and span in request.final_text
                ):
                    raise ConfirmationError("最终稿仍包含未授权敏感信息，请修改后再确认")
            if scan_residual_risks(request.final_text, allowed_spans=allowed_spans):
                raise ConfirmationError("最终稿仍包含未授权敏感信息，请修改后再确认")

            now = utc_now()
            token = ConfirmToken(
                draft_id=draft.draft_id,
                target_group_alias=alias,
                final_text_hash=text_hash,
                created_at=now,
                expires_at=now + self._token_ttl,
            )
            self._tokens[token.token_id] = token
            self._token_by_draft[draft.draft_id] = token.token_id
            return token.model_copy(deep=True)

    def consume_for_send(self, request: SendRequest) -> ConfirmToken:
        with self._lock:
            token = self._tokens.get(request.token_id)
            if token is None or token.consumed:
                raise ConfirmationError("No active confirmation token.")

            self._discard_token(token.draft_id)
            if token.invalidated_reason is not None:
                raise ConfirmationError("The confirmation token was revoked.")
            if token.expires_at <= utc_now():
                raise ConfirmationError("The confirmation token expired.")
            if not token.matches(request.final_text, request.target_group_alias):
                raise ConfirmationError("Confirm the updated text and target group.")

            token.consumed = True
            return token
