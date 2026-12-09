"""核心数据契约定义（Share with Care / 分享有界）。

设计原则：
1. 强类型校验：用 Pydantic v2 明确检查、复查、强确认、发送四阶段的数据边界。
2. 隐私最小化：群目标仅传递别名（target_group_alias），不承载真实 Webhook/密钥；
   审计日志（AuditLogEntry）不保存敏感原文。
3. 预留扩展空间：核心结构均带 `schema_version` 与 `metadata` 字典，
   便于 V1（本地网页 + Webhook）平滑升级到 V2（飞书应用机器人 + 交互卡片）
   以及对接离线评测数据集（TAB / PII Bench ZH / PrivacyLens）。
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


SCHEMA_VERSION = "0.1.0"


def compute_text_hash(text: str) -> str:
    """计算文本内容摘要，用于草稿防篡改与确认令牌绑定。"""
    normalized = text.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# 枚举定义（均继承 str 以便直接 JSON/YAML 序列化）
# ---------------------------------------------------------------------------


class ChannelType(str, Enum):
    """消息输入/发送通道类型（用于区分 V1/V2 与人工试用渠道）。"""

    WEB_WEBHOOK = "web_webhook"  # V1：本地网页 + 飞书群 Webhook
    FEISHU_BOT = "feishu_bot"  # V2：飞书自建应用机器人（私聊/卡片）
    MANUAL_COPY = "manual_copy"  # 微信/QQ 人工复制试用


class AudienceScope(str, Enum):
    """目标受众范围分类，用于情境化必要性判断。"""

    STAFF_INTERNAL = "staff_internal"  # 工作人员/小范围核对
    COURSE_TEAM = "course_team"  # 课程/社团/科研项目组
    PUBLIC_GROUP = "public_group"  # 跨组/大范围公开群
    CUSTOM = "custom"  # 自定义受众


class AuthorizationStatus(str, Enum):
    """涉及他人信息时的授权状态。"""

    UNKNOWN = "unknown"  # 未说明/待确认
    AUTHORIZED = "authorized"  # 已获明确授权
    UNAUTHORIZED = "unauthorized"  # 未获授权
    NOT_APPLICABLE = "not_applicable"  # 不涉及第三方隐私


class RiskCategory(str, Enum):
    """隐私风险分类（对齐 TAB / PII Bench ZH 评测维度）。"""

    DIRECT_IDENTIFIER = "direct_identifier"  # 直接标识符（姓名、学号、手机、身份证等）
    QUASI_IDENTIFIER = "quasi_identifier"  # 准标识符（组合后可定位个人）
    SENSITIVE_ATTRIBUTE = "sensitive_attribute"  # 敏感属性（健康/病史、家庭、财务等）
    THIRD_PARTY_PRIVACY = "third_party_privacy"  # 未授权第三方隐私
    OTHER = "other"


class RiskSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ActionDecision(str, Enum):
    """针对单条风险的处理建议。"""

    KEEP = "keep"  # 情境必要，可保留明文
    MASK = "mask"  # 部分遮蔽（如手机号打码）
    GENERALIZE = "generalize"  # 泛化/模糊表达
    OMIT = "omit"  # 建议省略


class CheckStatus(str, Enum):
    """检查流水线输出状态。"""

    NEEDS_CLARIFICATION = "needs_clarification"  # 缺少目的/受众/授权，需追问
    PASS_READY = "pass_ready"  # 未发现明显隐私风险，可确认发送
    REVISION_SUGGESTED = "revision_suggested"  # 建议采用修改稿后分享
    BLOCKED_ERROR = "blocked_error"  # 模型或工具异常，fail-closed 停止


class SendStatus(str, Enum):
    """发送执行结果状态（与伦理判断结果解耦）。"""

    SENT = "sent"  # 平台返回成功，仍建议接收端人工核对
    REJECTED = "rejected"  # 未确认/内容变更/目标非法/重复发送被本地拦截
    FAILED = "failed"  # 平台明确返回失败
    UNKNOWN = "unknown"  # 超时/断网导致结果不明，严禁盲目自动重发


# ---------------------------------------------------------------------------
# 基础模型（统一配置，预留扩展字段）
# ---------------------------------------------------------------------------


class BaseSchema(BaseModel):
    """项目内数据模型基类。"""

    model_config = ConfigDict(
        extra="forbid",  # 核心字段拼写错误尽早暴露；扩展信息统一放 metadata
        str_strip_whitespace=True,
    )


# ---------------------------------------------------------------------------
# 1. 检查阶段契约：接收与澄清 -> 识别与判断 -> 修改与复查
# ---------------------------------------------------------------------------


class ShareContext(BaseSchema):
    """分享情境信息（目的、受众、授权）。"""

    purpose: str = Field(default="", description="分享目的，如：跨组任务交接、活动集合通知")
    audience: str = Field(default="", description="目标受众描述，如：400人跨组协作群")
    audience_scope: AudienceScope = Field(
        default=AudienceScope.CUSTOM, description="标准化受众范围档位"
    )
    target_group_alias: Optional[str] = Field(
        default=None, description="目标群别名（如 staff / public），严禁传真实 Webhook"
    )
    authorization: AuthorizationStatus = Field(
        default=AuthorizationStatus.UNKNOWN, description="是否已获得相关当事人授权"
    )
    authorization_note: Optional[str] = Field(
        default=None, description="授权依据补充说明"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="预留扩展字段（如 V2 飞书会话上下文）"
    )


class CheckRequest(BaseSchema):
    """POST /api/check 或本地检查引擎的统一输入。"""

    schema_version: str = Field(default=SCHEMA_VERSION)
    raw_text: str = Field(..., min_length=1, description="用户主动提交的待检查原文")
    context: ShareContext = Field(default_factory=ShareContext)
    channel: ChannelType = Field(default=ChannelType.WEB_WEBHOOK)
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="预留扩展字段（如评测 case_id、飞书 event_id）"
    )


class RiskItem(BaseSchema):
    """单条隐私风险定位与可解释依据。"""

    span_text: str = Field(..., description="命中的原文片段")
    start_idx: Optional[int] = Field(default=None, ge=0, description="原文起始字符索引")
    end_idx: Optional[int] = Field(default=None, ge=0, description="原文结束字符索引")
    category: RiskCategory = Field(default=RiskCategory.OTHER)
    severity: RiskSeverity = Field(default=RiskSeverity.MEDIUM)
    recommended_action: ActionDecision = Field(default=ActionDecision.OMIT)
    reason: str = Field(..., min_length=1, description="向用户展示的修改理由")
    source: Literal["rule", "llm", "classifier", "review"] = Field(
        default="llm", description="检出来源：规则/本地LLM/降级分类器/二次复查"
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReviewReport(BaseSchema):
    """第 3 步“修改与复查”的校验报告：防隐私残留 + 防过度删减。"""

    passed: bool = Field(..., description="复查是否通过")
    semantic_checked: bool = Field(default=False, description="修改稿是否经过语义复查")
    residual_risks: list[RiskItem] = Field(
        default_factory=list, description="修改稿中仍残留的隐私风险"
    )
    info_loss_warnings: list[str] = Field(
        default_factory=list, description="疑似过度删减导致必要信息丢失的提示"
    )
    notes: Optional[str] = Field(default=None, description="复查补充说明")


class CheckResponse(BaseSchema):
    """检查引擎的统一输出（可供 Gradio 网页与 V2 飞书卡片共用）。"""

    schema_version: str = Field(default=SCHEMA_VERSION)
    draft_id: str = Field(
        default_factory=lambda: uuid4().hex, description="本次检查草稿唯一标识"
    )
    status: CheckStatus
    clarification_questions: list[str] = Field(
        default_factory=list, description="信息不足时向用户追问的问题列表"
    )
    risks: list[RiskItem] = Field(default_factory=list, description="识别出的风险列表")
    revised_text: Optional[str] = Field(
        default=None, description="建议修改稿（需追问或异常时可为空）"
    )
    kept_summary: list[str] = Field(
        default_factory=list, description="保留的必要信息摘要（如：人员安排、集合时间）"
    )
    omitted_summary: list[str] = Field(
        default_factory=list, description="省略或脱敏的隐私摘要（如：具体病因、联系电话）"
    )
    review: Optional[ReviewReport] = Field(
        default=None, description="二次复查报告，未通过复查时禁止直接放行"
    )
    draft_content_hash: Optional[str] = Field(
        default=None, description="建议稿 SHA-256 摘要，用于校验内容是否被修改"
    )
    error_message: Optional[str] = Field(
        default=None, description="BLOCKED_ERROR 时展示给用户的异常提示"
    )
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="预留扩展字段（如模型名、耗时、降级标记）"
    )


# ---------------------------------------------------------------------------
# 2. 强确认与发送阶段契约：确认锁 -> 发送适配器 -> 脱敏审计
# ---------------------------------------------------------------------------


class ConfirmRequest(BaseSchema):
    """用户核对最终稿与目标群后的确认请求。"""

    draft_id: str = Field(..., min_length=1)
    final_text: str = Field(..., min_length=1, description="用户确认（或微调后）的最终文本")
    target_group_alias: str = Field(
        ..., min_length=1, description="目标群别名（必须在后端白名单内）"
    )
    user_acknowledged: bool = Field(
        default=False, description="用户是否显式勾选/点击确认"
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("target_group_alias")
    @classmethod
    def forbid_raw_url(cls, value: str) -> str:
        lowered = value.lower()
        if lowered.startswith("http://") or lowered.startswith("https://"):
            raise ValueError("target_group_alias 只能传预配置群别名，禁止直接传入 URL/Webhook")
        return value


class ConfirmToken(BaseSchema):
    """一次性确认令牌：内容或目标群变化即失效，消费后防重发。"""

    token_id: str = Field(default_factory=lambda: uuid4().hex)
    draft_id: str
    target_group_alias: str
    final_text_hash: str
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime
    consumed: bool = Field(default=False)
    invalidated_reason: Optional[str] = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def matches(self, final_text: str, target_group_alias: str) -> bool:
        """校验待发内容与目标群是否与确认时完全一致。"""
        return (
            self.target_group_alias == target_group_alias
            and self.final_text_hash == compute_text_hash(final_text)
        )


class SendRequest(BaseSchema):
    """携带一次性确认令牌的发送请求。"""

    token_id: str = Field(..., min_length=1)
    final_text: str = Field(..., min_length=1)
    target_group_alias: str = Field(..., min_length=1)
    channel: ChannelType = Field(default=ChannelType.WEB_WEBHOOK)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SendResult(BaseSchema):
    """发送适配器统一返回结果。"""

    schema_version: str = Field(default=SCHEMA_VERSION)
    status: SendStatus
    target_group_alias: str
    channel: ChannelType = Field(default=ChannelType.WEB_WEBHOOK)
    platform_code: Optional[int] = Field(
        default=None, description="飞书接口返回业务码（成功通常为 0）"
    )
    platform_message_id: Optional[str] = Field(
        default=None, description="V2 应用消息 API 返回的 message_id"
    )
    elapsed_ms: Optional[int] = Field(default=None, ge=0)
    human_verification_required: bool = Field(
        default=True, description="是否需要接收同学在群内人工核对最终消息"
    )
    message: str = Field(..., description="面向用户/日志的清晰状态说明")
    timestamp: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuditLogEntry(BaseSchema):
    """脱敏测试与审计记录（最小化留存：严禁存储敏感原文）。"""

    schema_version: str = Field(default=SCHEMA_VERSION)
    case_id: str = Field(default_factory=lambda: uuid4().hex[:8])
    timestamp: datetime = Field(default_factory=utc_now)
    channel: ChannelType = Field(default=ChannelType.WEB_WEBHOOK)
    audience_scope: AudienceScope = Field(default=AudienceScope.CUSTOM)
    target_group_alias: Optional[str] = Field(default=None)
    check_status: CheckStatus
    risk_count: int = Field(default=0, ge=0)
    send_status: Optional[SendStatus] = Field(default=None)
    elapsed_ms: Optional[int] = Field(default=None, ge=0)
    is_duplicate_blocked: bool = Field(default=False)
    human_verified_match: Optional[bool] = Field(
        default=None, description="接收同学人工核对是否与确认稿一致"
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
