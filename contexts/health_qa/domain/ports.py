"""领域层端口协议（Ports）：实现 Clean Architecture / 依赖倒置。

硬约束：domain/ 层只依赖本文件中的 Protocol 抽象接口，严禁直接 import neo4j / pymilvus / redis / openai / FlagEmbedding。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional, Protocol, Set, Tuple, runtime_checkable

from schemas.qa import QAResponse, SourceItem

ENTITY_LABELS = (
    "Disease",
    "Symptom",
    "Drug",
    "Food",
    "Check",
    "Department",
    "Producer",
)

RELATION_TYPES = (  # 图谱合法关系白名单（与 Neo4j Schema 严格一致，供 NL2Cypher 校验）
    "has_symptom",
    "acompany_with",
    "no_eat",
    "do_eat",
    "recommand_eat",
    "command_drug",
    "recommand_drug",
    "drugs_of",
    "need_check",
    "belongs_to",
)


class LLMUnavailableError(RuntimeError):
    """LLM 未配置或调用失败时抛出的领域异常（用于触发降级链路）。"""


@dataclass
class RetrievedChunk:
    doc_name: str
    source: str
    location: str
    text: str
    score: float

    def to_source_item(self) -> SourceItem:
        return SourceItem(
            type="doc",
            name=self.doc_name,
            source=self.source,
            location=self.location,
            content=self.text[:2500],
        )


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMToolTurnResult:
    content: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)


@runtime_checkable
class GraphStorePort(Protocol):  # 知识图谱抽象端口（由 Neo4jGraphAdapter 实现，领域层零外部依赖）
    def health_check(self) -> Tuple[bool, str]: ...
    def ensure_name_indexes(self) -> None: ...
    def execute_readonly(  # 强制只读 Cypher 查询接口
        self, cypher: str, params: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]: ...
    def explain_readonly(  # EXPLAIN 计划预校验接口（不执行真实扫描，提前发现语法错误）
        self, cypher: str, params: Optional[Dict[str, Any]] = None
    ) -> None: ...
    def load_entity_vocab(self) -> Dict[str, Set[str]]: ...
    def close(self) -> None: ...


@runtime_checkable
class VectorStorePort(Protocol):  # 向量检索抽象端口（由 MilvusVectorAdapter 实现，支持无缝替换向量库）
    def health_check(self) -> Tuple[bool, str]: ...
    def hybrid_search(  # 稠密 + 稀疏混合检索 + 余弦相似度下限过滤
        self, query: str, top_k: int = 5, min_dense_score: float = 0.48
    ) -> List[RetrievedChunk]: ...


@runtime_checkable
class LLMPort(Protocol):  # 大模型抽象端口（由 OpenAILLMAdapter 实现，支持替换任意兼容模型）
    @property
    def is_available(self) -> bool: ...

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        fast: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str: ...

    def chat_json(
        self,
        messages: List[Dict[str, Any]],
        *,
        fast: bool = True,
        max_tokens: int = 500,
    ) -> Dict[str, Any]: ...

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        fast: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> LLMToolTurnResult: ...

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        fast: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Iterator[str]: ...

    def chat_with_tools_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        fast: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> LLMToolTurnResult: ...


@runtime_checkable
class CachePort(Protocol):
    def health_check(self) -> Tuple[bool, str]: ...
    async def get_or_compute(
        self,
        question: str,
        compute_fn: Callable[[], Awaitable[QAResponse]],
        session_id: Optional[str] = None,
    ) -> QAResponse: ...
