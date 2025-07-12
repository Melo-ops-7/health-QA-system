"""独立兜底降级层（FR-026 / FR-027 / 第 12 章）：集中管理知识源故障、LLM 故障与空证据兜底策略。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from schemas.qa import HEALTH_DISCLAIMER


@dataclass
class FallbackOutcome:
    answer: str
    status: str       # degraded | insufficient_evidence
    reliability: str  # verified | low_confidence | unverified | not_applicable
    notice: str


def build_no_evidence_fallback(*, kg_failed: bool, rag_failed: bool) -> FallbackOutcome:
    """当 KG 与 RAG 均未返回有效依据时（10.3 / 12.6 / ACC-020 严禁虚构）。"""
    if kg_failed and rag_failed:  # 图谱与向量库双宕机时返回服务降级提示
        return FallbackOutcome(
            answer="当前大健康知识检索服务暂时不可用，请稍后重试或联系系统维护人员。",
            status="degraded",
            reliability="not_applicable",
            notice="服务提示：部分底层知识服务暂时不可用，系统已安全降级处理。",
        )
    return FallbackOutcome(
        answer=(
            "抱歉，当前在星邻大健康本地知识库与医学资料中未能检索到与您问题直接对应的充分依据。"
            "为避免提供不准确的健康信息，系统无法就此给出确定结论，建议补充更具体的症状或疾病名称，或直接咨询专业医生。"
        ),
        status="insufficient_evidence",  # 纯未命中依据时如实拒答，严禁模型编造
        reliability="low_confidence",
        notice=f"依据不足提示：本地知识库未检索到直接支持信息。{HEALTH_DISCLAIMER}",
    )


def build_llm_failure_fallback(
    *, kg_answer: str, rag_chunks: List[Dict[str, str]], max_chars: int = 1200
) -> FallbackOutcome:
    """当主回答 LLM 生成/工具调用失败时，降级返回直接检索到的图谱或文献内容（FR-026 / 12.3）。"""
    parts: List[str] = []
    if kg_answer:  # 优先保留结构化图谱直出结果
        parts.append(kg_answer)
    if rag_chunks:
        top = rag_chunks[0]
        parts.append(
            f"相关资料参考（来源：{top['doc_name']} / {top['location']}）：\n{top['text'][:350]}"
        )
    text = "\n\n".join(parts) if parts else "当前智能问答服务暂时繁忙，请稍后重试。"
    if len(text) > max_chars:  # 控制降级直出长度，避免原始切片过长
        text = text[: max_chars - 20].rstrip() + "……（内容已精简）"

    return FallbackOutcome(
        answer=text,
        status="degraded",
        reliability="verified" if (kg_answer and not rag_chunks) else "unverified",  # 纯图谱直出可信，含原始文献切片标未核验
        notice=f"降级提示：智能综合服务当前处于备用检索模式，以上为直接从知识库检索的参考信息。{HEALTH_DISCLAIMER}",
    )
