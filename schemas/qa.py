"""API 请求与响应数据模型（严格对齐需求 14.13 / 14.14 / 15 章）。"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

HEALTH_DISCLAIMER = (
    "提示：以上信息仅作为大健康知识咨询参考，不构成医疗诊断、处方或执业建议；"
    "如身体持续不适或涉及用药调整，请及时咨询专业医生。"
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=1000)


class QARequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="用户中文自然语言健康问题")
    session_id: Optional[str] = Field(  # 按会话隔离短期记忆与 Redis 缓存，开启新对话换新 ID
        default=None,
        max_length=64,
        description="可选会话 ID；传入后启用会话内短期记忆与窗口裁剪，不传则按无状态单轮模式运行",
    )
    history: List[HistoryMessage] = Field(  # 服务重启后切回旧对话时用于恢复上下文，新对话恒为空
        default_factory=list,
        max_length=20,
        description="可选前端本会话近期历史消息（仅当服务端重启导致内存会话为空时用于恢复当前对话上下文）",
    )


class SourceItem(BaseModel):
    type: Literal["kg", "doc"] = Field(..., description="知识来源类型：kg(结构化图谱) / doc(非结构化文献)")
    name: str = Field(..., description="知识条目或资料名称")
    source: str = Field(default="", description="来源出处")
    location: str = Field(default="", description="定位信息（章节/字段/节点）")
    content: str = Field(default="", description="检索命中的原始依据全文片段，供前端侧边栏溯源与标绿定位")


class QAResponse(BaseModel):
    status: Literal["success", "degraded", "insufficient_evidence", "rejected", "error"] = Field(
        ..., description="回答状态"
    )
    answer: str = Field(..., description="面向用户的清晰自然语言回答")
    route: str = Field(default="unknown", description="内部处理模式摘要（不含敏感技术细节）")
    sources: List[SourceItem] = Field(default_factory=list, description="可追溯的知识来源列表")
    reliability: Literal["verified", "low_confidence", "unverified", "not_applicable"] = Field(
        default="unverified", description="回答可靠性检查结果"
    )
    cached: bool = Field(default=False, description="是否命中重复问题缓存")
    notice: str = Field(default=HEALTH_DISCLAIMER, description="大健康咨询边界或异常提示信息")
    session_id: Optional[str] = Field(default=None, description="当前会话 ID（启用短期记忆时返回）")
    rewritten_question: Optional[str] = Field(
        default=None, description="若结合上下文补全了省略主语的追问，展示补全后的问题"
    )
    memory_messages: int = Field(default=0, description="裁剪后当前会话在 InMemorySaver 中保留的消息条数")
    tools_used: List[str] = Field(default_factory=list, description="本次回答调用的知识通道/工具列表（便于评测与追溯）")
    hop_count: int = Field(default=0, description="本次问答实际执行的检索跳数")
    unsupported_snippets: List[str] = Field(
        default_factory=list,
        description="核验识别出的依据外补充原句/短语，供前端分段标黄高亮",
    )


class ComponentHealth(BaseModel):
    status: Literal["up", "down", "unconfigured"]
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"]
    components: Dict[str, ComponentHealth]
