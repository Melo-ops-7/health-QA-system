"""受只读与白名单安全护栏保护的自然语言转 Cypher（NL2Cypher）领域服务：生成 -> 白名单校验 -> EXPLAIN 预校验 -> 失败自修复(1次) -> 只读执行 -> 格式化。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from contexts.health_qa.domain.ports import GraphStorePort, LLMPort, LLMUnavailableError
from contexts.health_qa.domain.prompts import NL2CYPHER_PROMPT
from contexts.health_qa.domain.validators import (
    CypherSchemaError,
    UnsafeQueryError,
    validate_readonly_cypher,
)
from core.logging import logger
from schemas.qa import SourceItem

_REPAIR_TEMPLATE = (
    "你刚才生成的只读 Cypher 未通过安全白名单或 Neo4j EXPLAIN 预校验，请严格根据错误原因修正后重新输出 JSON "
    '{{"cypher": "MATCH ... RETURN ... LIMIT 25"}}。\n\n'
    "原始用户问题：{question}\n"
    "失败的 Cypher：{failed_cypher}\n"
    "校验报错：{error_msg}"
)


@dataclass
class NL2CypherResult:
    success: bool
    summary: str = ""
    cypher: str = ""
    rows: List[Dict[str, Any]] = field(default_factory=list)
    sources: List[SourceItem] = field(default_factory=list)
    error_reason: str = ""
    repaired: bool = False  # 标记是否通过 EXPLAIN/白名单报错反馈自动修复成功


class NL2CypherService:
    def __init__(self, graph_port: GraphStorePort, llm_port: LLMPort):
        self.graph = graph_port
        self.llm = llm_port

    def _generate_cypher(
        self,
        question: str,
        *,
        failed_cypher: Optional[str] = None,
        error_msg: Optional[str] = None,
    ) -> str:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": "你是严谨的 Neo4j 只读 Cypher 生成器，只输出合法 JSON。"},
            {"role": "user", "content": NL2CYPHER_PROMPT.format(question=question)},
        ]
        if failed_cypher and error_msg:
            messages.append(
                {
                    "role": "user",
                    "content": _REPAIR_TEMPLATE.format(
                        question=question,
                        failed_cypher=failed_cypher,
                        error_msg=error_msg,
                    ),
                }
            )
        res = self.llm.chat_json(messages, fast=True, max_tokens=300)
        return str(res.get("cypher") or "").strip()

    def query(self, question: str) -> NL2CypherResult:
        if not self.llm.is_available:
            return NL2CypherResult(success=False, error_reason="llm_unavailable")

        cypher = ""
        last_error_reason = ""
        last_error_msg = ""
        repaired = False

        # 最多尝试 2 轮：首轮生成 + 若白名单或 EXPLAIN 预校验失败则带报错信息自修复 1 次
        for attempt in range(2):
            try:
                cypher = self._generate_cypher(
                    question,
                    failed_cypher=cypher if attempt == 1 else None,
                    error_msg=last_error_msg if attempt == 1 else None,
                )
            except LLMUnavailableError:
                return NL2CypherResult(success=False, error_reason="llm_failed")

            if not cypher:
                return NL2CypherResult(success=False, error_reason="empty_cypher")

            # 第 1 关：只读/防拖库安全拦截（写操作绝不重试，直接拒绝） + Schema 标签/关系/LIMIT 白名单校验
            try:
                validate_readonly_cypher(cypher, strict_nl2cypher=True)
            except UnsafeQueryError as exc:
                logger.warning("NL2Cypher 生成了不安全语句并被拦截: %s", exc)
                return NL2CypherResult(success=False, cypher=cypher, error_reason="unsafe_cypher_blocked")
            except CypherSchemaError as exc:
                logger.warning("NL2Cypher 第 %d 轮未通过 Schema 白名单校验: %s", attempt + 1, exc)
                last_error_reason = "schema_validation_failed"
                last_error_msg = str(exc)
                if attempt == 0:
                    continue
                return NL2CypherResult(success=False, cypher=cypher, error_reason=last_error_reason)

            # 第 2 关：Neo4j EXPLAIN 计划预校验（提前暴露 Cypher 语法错误，不执行真实查询）
            if hasattr(self.graph, "explain_readonly"):
                try:
                    self.graph.explain_readonly(cypher)
                except UnsafeQueryError as exc:
                    logger.warning("NL2Cypher EXPLAIN 拦截不安全语句: %s", exc)
                    return NL2CypherResult(success=False, cypher=cypher, error_reason="unsafe_cypher_blocked")
                except Exception as exc:
                    logger.warning("NL2Cypher 第 %d 轮 EXPLAIN 预校验失败: %s", attempt + 1, exc)
                    last_error_reason = "explain_failed"
                    last_error_msg = f"EXPLAIN 语法/计划校验失败: {exc}"
                    if attempt == 0:
                        continue
                    return NL2CypherResult(success=False, cypher=cypher, error_reason=last_error_reason)

            repaired = attempt == 1
            break

        try:
            rows = self.graph.execute_readonly(cypher)  # 第 3 关：在 Neo4j 只读事务中执行已过预校验的查询
        except Exception as exc:
            logger.warning("NL2Cypher 执行失败: %s", type(exc).__name__)
            return NL2CypherResult(success=False, cypher=cypher, error_reason="execution_failed", repaired=repaired)

        if not rows:
            return NL2CypherResult(success=False, cypher=cypher, rows=[], error_reason="empty_rows", repaired=repaired)

        # 4. 格式化为结构化文本事实（绝不向最终用户暴露原始 Cypher）
        formatted_lines: List[str] = []
        for row in rows[:20]:
            parts = []
            for k, v in row.items():
                if v is None or v == "" or v == []:
                    continue
                val_str = "、".join(str(x) for x in v[:10]) if isinstance(v, list) else str(v)
                parts.append(f"{k}: {val_str}")
            if parts:
                formatted_lines.append("；".join(parts))

        summary = "\n".join(formatted_lines)
        sources = [
            SourceItem(
                type="kg",
                name=question[:30],
                source="星邻大健康知识图谱",
                location="图谱结构化关系查询",
                content=summary[:2500],
            )
        ]
        return NL2CypherResult(
            success=bool(summary),
            summary=summary,
            cypher=cypher,
            rows=rows[:20],
            sources=sources,
            repaired=repaired,
        )
