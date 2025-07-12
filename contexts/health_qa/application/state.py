"""应用编排层共享状态定义（含短期记忆 messages 与 add_messages reducer）。"""

from __future__ import annotations

from typing import Annotated, Dict, List, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from schemas.qa import SourceItem


class QAState(TypedDict, total=False):
    # 由 InMemorySaver 持久化、通过 trim_messages + RemoveMessage 做窗口裁剪的对话消息列表
    messages: Annotated[List[AnyMessage], add_messages]  # LangGraph 内置合并器：追加消息或按 ID 删除过期消息

    # 当前轮次的瞬时字段（每轮显式重置，防串轮）
    raw_question: str
    question: str
    rewritten_question: str  # 结合会话上下文指代消解后的独立检索问题
    route: str  # rejected | direct_simple | kg_fixed | rag | react_agent | hybrid_multihop
    direct_type: str  # greeting | vague_health | out_of_domain | ""
    direct_reply: str
    kg_matched: bool
    kg_answer: str
    kg_intents: List[str]
    kg_entities: Dict[str, List[str]]
    kg_facts: List[str]
    rag_chunks: List[Dict[str, str]]
    sources: List[SourceItem]
    tools_used: List[str]
    hop_count: int  # ReAct 多跳工具调用计数，受 max_react_hops 约束
    search_query: str
    draft_answer: str
    final_answer: str
    status: str  # success | degraded | insufficient_evidence | rejected | error
    reliability: str  # verified | low_confidence | unverified | not_applicable
    unsupported_snippets: List[str]
    allow_general_fallback: bool  # 本地无命中时是否允许回退通用常识（需黄框提示非本地数据）
    skip_guardrail: bool  # 跳过事实核验护栏（用于通用常识/医院目录/记忆回忆等非本地场景）
    notice: str
    kg_failed: bool
    rag_failed: bool
    llm_failed: bool
