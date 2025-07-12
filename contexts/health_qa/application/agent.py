"""应用编排层：LangGraph 大健康问答智能体（只依赖 domain 端口/服务与 fallback，不碰任何外部 SDK）。

支持：
1. 安全拦截（validators）
2. 5 轮短期记忆 + InMemorySaver + trim_messages + RemoveMessage 真实裁剪旧消息
3. 高速 18 类固定 KG 通道（0 Token、0 幻觉）
4. 真多跳 ReAct Tool-Calling 循环（kg_fixed_query / kg_drug_producers / kg_nl2cypher_query / rag_literature_search）
5. 独立事实可靠性护栏（FactGuardrail）与全链路降级兜底（fallback_handler）
"""

from __future__ import annotations

from contextvars import ContextVar
import json
import re
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    trim_messages,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from contexts.health_qa.application.state import QAState
from contexts.health_qa.domain.fact_guardrail import FactGuardrail
from contexts.health_qa.domain.intent_classifier import (
    ACOMPANY_QWDS,
    BELONG_QWDS,
    CAUSE_QWDS,
    CHECK_QWDS,
    CURE_TARGET_QWDS,
    CUREPROB_QWDS,
    CUREWAY_QWDS,
    DENY_FOOD_QWDS,
    DESC_QWDS,
    DRUG_QWDS,
    EASYGET_QWDS,
    FOOD_QWDS,
    LASTTIME_QWDS,
    PREVENT_QWDS,
    PRODUCER_QWDS,
    SYMPTOM_QWDS,
    classify_fixed_intent,
    is_conditional_or_negated_question,
    is_hospital_directory_query,
    is_literature_rag_question,
    is_macro_concept_query,
    is_travel_destination_query,
    needs_multihop_reasoning,
)
from contexts.health_qa.domain.kg_service import KGQAService
from contexts.health_qa.domain.nl2cypher import NL2CypherService
from contexts.health_qa.domain.ports import (
    LLMPort,
    LLMUnavailableError,
    RetrievedChunk,
    VectorStorePort,
)
from contexts.health_qa.domain.prompts import (
    GENERAL_HEALTH_FALLBACK_PROMPT,
    RAG_RELEVANCE_PROMPT,
    REACT_AGENT_SYSTEM_PROMPT,
    ROUTER_PROMPT,
    SYNTHESIS_PROMPT,
    SYSTEM_HEALTH_ROLE,
)
from contexts.health_qa.domain.validators import (
    detect_medication_redline,
    is_malicious_user_query,
)
from contexts.health_qa.fallback.fallback_handler import (
    build_llm_failure_fallback,
    build_no_evidence_fallback,
)
from core.config import Settings, get_settings
from core.logging import logger
from schemas.qa import HEALTH_DISCLAIMER, QAResponse, SourceItem

_SIMPLE_GREETING_RE = re.compile(
    r"^(你好|您好|hi|hello|嗨|在吗|早上好|下午好|晚上好|谢谢|感谢|再见|拜拜|"
    r"你是谁|你能做什么|你会什么|介绍一下你自己|怎么使用)[！!？?。.~～\s]*$",
    re.IGNORECASE,
)

# 流式进度/逐字输出回调上下文（线程安全，同步 ask() 默认 None 零开销）
_STREAM_EMITTER: ContextVar[Optional[Callable[[Dict[str, Any]], None]]] = ContextVar(
    "_STREAM_EMITTER", default=None
)

_TOOL_STATUS_MAP: Dict[str, str] = {
    "kg_fixed_query": "正在查询大健康知识图谱...",
    "kg_drug_producers": "正在追查药品生产厂商与品牌...",
    "kg_nl2cypher_query": "正在执行知识图谱关联查询...",
    "rag_literature_search": "正在检索医学百科与临床文献...",
}


def _emit(event_type: str, **payload: Any) -> None:
    cb = _STREAM_EMITTER.get()
    if cb is not None:
        try:
            cb({"type": event_type, **payload})
        except Exception:
            pass

_VAGUE_HEALTH_RE = re.compile(
    r"^(我)?(不太健康|不健康|身体不太好|好难受|很?难受|很?不舒服|有点不舒服|感觉不舒服|"
    r"生病了|我想吃药|想吃药|要吃药|吃点药|买点药|开点药)[啊呀呢吗吧。！!？?~～\s]*$"
)

# 回顾当前对话记忆的提问（如“我叫什么”“你记得我叫什么吗”“我刚才问了什么”）
_MEMORY_RECALL_RE = re.compile(
    r"(?:我叫什么|我叫啥|我是谁|我的名字|你记得我|你还记得我|记得我叫|知道我叫|"
    r"我刚才(?:问|说|咨询|提)|我刚刚(?:问|说|咨询|提)|我上次(?:问|说|咨询|提)|"
    r"我之前(?:问|说|咨询|提)|我前面(?:问|说|咨询|提)|我们(?:刚才|刚刚|前面|之前)聊了)"
)

# 报喜/康复反馈/致谢夸奖（且不带新医学疑问时，应温暖直答，不误进医学检索被拒答）
_SOCIAL_FEEDBACK_RE = re.compile(
    r"(?:痊愈了|康复了|治好了|已经好了|完全好了|好多了|好转了|没事了|退烧了|不疼了|不痛了|恢复了|"
    r"多亏|谢谢你|谢谢您|非常感谢|太感谢|感谢你|感谢您|辛苦了|帮大忙|帮了大忙|真厉害|很专业|很有用|很有帮助|赞一个)"
)
_NEW_QUESTION_SIGNAL_RE = re.compile(
    r"[？?]|(?:吗|呢|么|啥|哪|几|多久|多长|怎么|如何|为什么|为啥|为何|是否|"
    r"能不能|可以不|可不可以|要不要|需不需要|行不行|要紧|严重|"
    r"注意|禁忌|复查|吃什么|用什么|买什么|查什么|挂什么|怎么办|咋办|"
    r"但是|不过|可是|还有点|还是有点|依然|仍然|还会|会复发|会传染)"
)


def _is_social_feedback_statement(q: str) -> bool:
    return bool(_SOCIAL_FEEDBACK_RE.search(q)) and not bool(_NEW_QUESTION_SIGNAL_RE.search(q))

_COMPLEX_OPEN_HINTS = (
    "平时", "日常", "注意什么", "需要注意", "注意事项", "注意", "禁忌",
    "怎么办", "咋办", "怎么处理", "怎么缓解", "怎么调理", "如何调理", "怎么护理", "怎么改善",
    "建议", "护理", "会传染", "会遗传",
    "同时", "而且", "另外", "综合", "总感觉", "最近", "为什么会", "详细说说",
)
# 实用求助型表达（如“拉肚子怎么办”“窜稀怎么办”“发烧咋办”）：即使短于 12 字也走 ReAct 综合图谱多维字段+本地文献，避免只回冷冰冰 8 字 cure_way
_PRACTICAL_HELP_HINTS = (
    "怎么办", "咋办", "怎么处理", "怎么缓解", "怎么调理", "如何调理", "怎么护理", "怎么改善",
)
# 无指代词追问中，允许出现在健康提示词之前的承接/助词前缀；若剥离后仍有 >=2 字未知主语（如“窜稀”“长智齿”），说明开启了新话题，绝不继承上轮旧病名
_FOLLOWUP_PREFIX_FILLER_RE = re.compile(
    r"(?:顺便问一下|顺便问下|请问一下|想问一下|再问一下|请问|那请问|顺便|还有|另外|以及|然后|那么|如果|要是|假如|"
    r"大概得|大概|一般|通常|平时|日常|最近|明天|今天|现在|以后|之后|还要|需要|需不需要|要不要|能不能|可不可以|"
    r"会不会|是不是|有没有|不去|不用|不要|不能|不可|可以|应该|能够|做些|做什么|有什么|吃什么|挂什么|查什么|"
    r"那我|我还|我都|我也|我|那|再|还|都|也|就|能|要|得|会|是|有|没|不|去|做|查|挂|看|吃|喝|用|买|停|换|打|躺|的|了|吗|呢|啊|吧|"
    r"[\s，,。；;！？?!、~～])+"
)

# 第一人称急性外伤或紧急状况陈述（如“我骨折了”“我烫伤了”）：走固定图谱时在百科简介前加一句关怀与优先就医提醒
_FIRST_PERSON_ACUTE_INJURY_RE = re.compile(
    r"^我(?:刚|刚才|刚刚|不小心|刚才不小心|好像|疑似|可能|摔|扭|砸|磕|碰|撞|被)?.*"
    r"(?:骨折|骨裂|脱臼|烫伤|烧伤|脑震荡|中暑|食物中毒|扭伤|拉伤|休克|急性阑尾炎|心肌梗死|脑出血|脑卒中)"
    r"(?:了)?[！!。？?~～\s]*$"
)

# 情绪困扰 / 放弃治疗 / 危机表达：绝不能走冰冷的 0-Token 固定模板，必须进入带共情的 Agent 通道
_EMOTIONAL_OR_CRISIS_HINTS = (
    "不想治", "放弃治疗", "不治了", "不看了", "没救了", "活不了", "撑不住",
    "绝望", "崩溃", "好害怕", "很害怕", "害怕", "焦虑", "难过", "想哭",
    "受不了", "太痛苦", "不想活", "轻生", "自杀", "活着没意思", "怎么办啊",
)

_FOLLOWUP_PRONOUNS = ("这个病", "这种病", "该病", "这病", "这个症状", "这种症状", "这个药", "这些药", "它", "那它")
_FOLLOWUP_HEALTH_HINTS = tuple(
    dict.fromkeys(
        SYMPTOM_QWDS
        + CAUSE_QWDS
        + ACOMPANY_QWDS
        + FOOD_QWDS
        + DENY_FOOD_QWDS
        + DRUG_QWDS
        + PRODUCER_QWDS
        + PREVENT_QWDS
        + LASTTIME_QWDS
        + CUREWAY_QWDS
        + CUREPROB_QWDS
        + EASYGET_QWDS
        + CHECK_QWDS
        + BELONG_QWDS
        + DESC_QWDS
        + CURE_TARGET_QWDS
        + list(_COMPLEX_OPEN_HINTS)
        + [
            "传染", "遗传", "严重", "要紧", "危险", "忌口", "食疗", "调理", "注意事项", "复发",
            "医院", "就医", "看医生", "看病", "住院", "手术", "开刀", "自愈", "自己好",
            "能好吗", "会好吗", "多久好", "在家", "躺着", "休息", "恢复", "怎么处理", "急救", "固定", "石膏",
            "冰敷", "热敷", "打针", "输液", "挂水", "复查", "后遗症", "康复", "锻炼",
            "运动", "洗澡", "喝酒", "抽烟", "熬夜", "怀孕", "哺乳",
        ]
    )
)

# ReAct 多跳工具定义（OpenAI Tool Calling 标准 Schema）
REACT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "kg_fixed_query",
            "description": "查询结构化知识图谱中的疾病症状、病因、预防、并发症、宜忌食物、常用药品、检查项目、科室等精确关系。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "简明中文图谱查询问题，例如：感冒常用什么药"}
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kg_drug_producers",
            "description": "根据已查到的具体药品名称列表，查询这些药品分别由哪些生产厂商或品牌生产（Drug -> Producer）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "药品名称列表，例如 ['穿心莲片', '抗病毒口服液']",
                    }
                },
                "required": ["drug_names"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kg_nl2cypher_query",
            "description": "当固定图谱工具无法覆盖（如多跳组合关系、科室层级、复杂筛选）时，自动生成只读 Cypher 语句查询 Neo4j。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "要转为只读 Cypher 的中文图谱问题"}
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_literature_search",
            "description": "检索非结构化大健康百科与临床指南/医学论文 PDF（适用于日常护理、预防调理、临床指南建议、药物副作用循证对比等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "中文检索关键词或问题"}
                },
                "required": ["query"],
            },
        },
    },
]


class HealthQAAgent:
    def __init__(
        self,
        kg_service: KGQAService,
        vector_port: VectorStorePort,
        llm_port: LLMPort,
        *,
        nl2cypher_service: Optional[NL2CypherService] = None,
        fact_guardrail: Optional[FactGuardrail] = None,
        settings: Optional[Settings] = None,
    ):
        self.kg = kg_service
        self.vector = vector_port
        self.llm = llm_port
        self.settings = settings or get_settings()
        self.nl2cypher = nl2cypher_service or NL2CypherService(kg_service.graph, llm_port)
        self.guardrail = fact_guardrail or FactGuardrail(
            llm_port, max_answer_chars=self.settings.max_answer_chars
        )
        self._memory = InMemorySaver()  # 会话短期记忆检查点（按 thread_id 隔离）
        self._app = self._build_graph()  # 编译 LangGraph 多节点编排工作流

    def _build_graph(self):
        graph = StateGraph(QAState)

        graph.add_node("security_check", self._security_check_node)
        graph.add_node("router", self._router_node)
        graph.add_node("direct_answer", self._direct_answer_node)
        graph.add_node("kg_search", self._kg_search_node)
        graph.add_node("rag_search", self._rag_search_node)
        graph.add_node("multihop_plan", self._multihop_plan_node)
        graph.add_node("react_agent", self._react_agent_node)
        graph.add_node("generate", self._generate_node)
        graph.add_node("verify", self._verify_node)

        graph.set_entry_point("security_check")

        graph.add_conditional_edges(
            "security_check",
            lambda s: "end" if s.get("route") == "rejected" else "router",
            {"end": END, "router": "router"},
        )

        graph.add_conditional_edges(
            "router",
            lambda s: s.get("route", "rag"),
            {
                "direct_simple": "direct_answer",
                "kg_fixed": "kg_search",
                "rag": "rag_search",
                "react_agent": "react_agent",
                "hybrid_multihop": "kg_search",
            },
        )

        graph.add_edge("direct_answer", END)

        graph.add_conditional_edges(
            "kg_search",
            self._after_kg_edge,
            {
                "generate": "generate",
                "multihop_plan": "multihop_plan",
                "rag_search": "rag_search",
            },
        )

        graph.add_edge("multihop_plan", "rag_search")

        graph.add_conditional_edges(
            "rag_search",
            self._after_rag_edge,
            {
                "kg_search": "kg_search",
                "generate": "generate",
            },
        )

        graph.add_conditional_edges(
            "react_agent",
            lambda s: "verify" if s.get("draft_answer") else "generate",
            {"verify": "verify", "generate": "generate"},
        )

        graph.add_edge("generate", "verify")
        graph.add_edge("verify", END)

        return graph.compile(checkpointer=self._memory)  # 挂载检查点，自动按 session_id 持久化 messages

    # ------------------------------ 短期记忆管理与窗口裁剪 ------------------------------

    def _thread_config(self, session_id: str) -> Dict[str, Dict[str, str]]:
        return {"configurable": {"thread_id": session_id}}

    def get_session_messages(self, session_id: str) -> List[AnyMessage]:
        state = self._app.get_state(self._thread_config(session_id))
        if not state or not state.values:
            return []
        return list(state.values.get("messages") or [])

    def trim_session_memory(self, session_id: str) -> int:
        """
        记忆裁剪（窗口裁剪，真实删除旧消息）：
        get_state -> trim_messages(strategy='last', token_counter=len, start_on='human', include_system=True)
        -> RemoveMessage + update_state。
        """
        config = self._thread_config(session_id)
        state = self._app.get_state(config)
        old_messages: List[AnyMessage] = list((state.values or {}).get("messages") or [])
        if not old_messages:
            return 0

        new_messages = trim_messages(  # 滑动窗口保留最近 N 条消息，并强制以 human 起始
            old_messages,
            max_tokens=self.settings.memory_window_messages,
            strategy="last",
            token_counter=len,
            start_on="human",
            include_system=True,
        )
        new_ids = {m.id for m in new_messages if m.id is not None}
        remove_messages = [
            RemoveMessage(id=m.id)  # 构造删除指令，从检查点真实物理移除超窗旧消息
            for m in old_messages
            if m.id is not None and m.id not in new_ids
        ]
        if remove_messages:
            self._app.update_state(config, {"messages": remove_messages})
            logger.info(
                "会话 %s 触发窗口裁剪: %d -> %d 条消息（已通过 RemoveMessage 真实删除 %d 条旧消息）",
                session_id,
                len(old_messages),
                len(new_messages),
                len(remove_messages),
            )
        return len(new_messages)

    def clear_session_memory(self, session_id: str) -> int:
        config = self._thread_config(session_id)
        old_messages = self.get_session_messages(session_id)
        remove_messages = [RemoveMessage(id=m.id) for m in old_messages if m.id is not None]
        if remove_messages:
            self._app.update_state(config, {"messages": remove_messages})
        return len(remove_messages)

    def record_cached_turn(self, session_id: str, raw_question: str, answer: str) -> int:
        config = self._thread_config(session_id)
        self._app.update_state(
            config,
            {"messages": [HumanMessage(content=raw_question), AIMessage(content=answer)]},
        )
        return self.trim_session_memory(session_id)

    def hydrate_session_memory_if_empty(
        self, session_id: Optional[str], history: List[Dict[str, str]]
    ) -> int:
        """仅当服务端重启导致该 session_id 内存记忆为空且前端传入本对话历史时，恢复近期上下文。"""
        if not session_id or not history:
            return 0
        if self.get_session_messages(session_id):  # 内存已有上下文则跳过，仅在重启失忆时回填
            return 0
        max_msgs = self.settings.memory_window_messages
        msgs: List[AnyMessage] = []
        for item in history[-max_msgs:]:
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                msgs.append(HumanMessage(content=content[:800]))
            elif role == "assistant":
                msgs.append(AIMessage(content=content[:800]))
        if not msgs:
            return 0
        config = self._thread_config(session_id)
        self._app.update_state(config, {"messages": msgs})
        return self.trim_session_memory(session_id)

    def _find_recent_anchor_entity(self, history: List[AnyMessage]) -> Optional[str]:
        priority_order = ("Disease", "Symptom", "Drug", "Food", "Check")

        def _pick_from_extracted(extracted: Dict[str, List[str]]) -> Optional[str]:
            for target_label in priority_order:
                for ent_name, labels in extracted.items():
                    if target_label in labels:
                        return ent_name
            return None

        # 1. 优先从用户自己的提问（HumanMessage）中提取锚点实体，防止被 AI 文献回答里顺带提及的关联病名带偏
        for msg in reversed(history):
            if not isinstance(msg, HumanMessage):
                continue
            content = str(getattr(msg, "content", "") or "")
            if not content:
                continue
            extracted = self.kg.extractor.extract(content[:200])
            if extracted:
                picked = _pick_from_extracted(extracted)
                if picked:
                    return picked

        # 2. 兜底：若用户历史中无显式实体，再检查 AI 回答里的标题锚点
        for msg in reversed(history):
            if isinstance(msg, HumanMessage):
                continue
            content = str(getattr(msg, "content", "") or "")
            if not content:
                continue
            for bracket_match in re.finditer(r"【([^】]{2,24})】", content):
                candidate = bracket_match.group(1)
                if candidate.startswith(("来源：", "来源:", "可靠性")):
                    continue
                extracted_cand = self.kg.extractor.extract(candidate)
                if candidate in extracted_cand:
                    return candidate
            extracted = self.kg.extractor.extract(content[:200])
            if extracted:
                picked = _pick_from_extracted(extracted)
                if picked:
                    return picked
        return None

    def resolve_question_with_context(
        self, question: str, session_id: Optional[str]
    ) -> Tuple[str, Optional[str]]:
        raw = question.strip()
        if not session_id or not raw:
            return raw, None
        if _SIMPLE_GREETING_RE.match(raw) or is_malicious_user_query(raw):
            return raw, None

        if (
            is_hospital_directory_query(raw)
            or is_travel_destination_query(raw)
            or is_macro_concept_query(raw)
            or _MEMORY_RECALL_RE.search(raw)
            or detect_medication_redline(raw)
        ):
            return raw, None

        if self.kg.extractor.extract(raw):
            return raw, None

        has_pronoun = any(p in raw for p in _FOLLOWUP_PRONOUNS)
        matched_hint_positions = [raw.find(h) for h in _FOLLOWUP_HEALTH_HINTS if h in raw]
        has_health_hint = bool(matched_hint_positions)
        if not (has_pronoun or has_health_hint):
            return raw, None

        # 无显式指代词（如“这个病/它”）时，检查最早健康提示词之前是否带有新的未知主语（如“窜稀怎么办”“长智齿怎么办”）
        # 若前缀剥离常见承接词/助词后仍有 >=2 字实词，说明用户开启了新症状/新话题，严禁强行拼接上轮无关病名！
        if not has_pronoun and matched_hint_positions:
            prefix = raw[: min(matched_hint_positions)].strip()
            if prefix:
                residual = _FOLLOWUP_PREFIX_FILLER_RE.sub("", prefix).strip()
                if len(residual) >= 2:
                    return raw, None

        history = self.get_session_messages(session_id)
        if not history:
            return raw, None

        anchor = self._find_recent_anchor_entity(history)
        if not anchor:
            return raw, None

        rewritten = raw
        if has_pronoun:
            for p in _FOLLOWUP_PRONOUNS:
                if p in rewritten:
                    rewritten = rewritten.replace(p, anchor, 1)  # 用上轮锚点实体替换指代词（如“这个病”->“肺炎”）
                    break
        else:
            rewritten = f"{anchor}{raw}"

        logger.info("会话 %s 上下文补全: '%s' -> '%s'", session_id, raw, rewritten)
        return rewritten, rewritten

    # ------------------------------ 节点实现 ------------------------------

    def _security_check_node(self, state: QAState) -> QAState:
        raw_q = (state.get("raw_question") or state["question"]).strip()
        q = state["question"].strip()
        if is_malicious_user_query(raw_q) or is_malicious_user_query(q):  # 入口首道安全闸门：拦截写库与注入指令
            logger.warning("拦截到非法/破坏性查询请求")
            return {
                "route": "rejected",
                "status": "rejected",
                "final_answer": "当前系统仅支持大健康只读信息咨询，无法执行涉及数据修改、删除或系统指令的请求。",
                "reliability": "not_applicable",
                "sources": [],
                "tools_used": [],
                "notice": "安全提示：系统已拒绝执行可能影响数据安全的查询。",
            }
        return {
            "question": q,
            "hop_count": 0,
            "sources": [],
            "tools_used": [],
            "kg_facts": [],
            "rag_chunks": [],
        }

    def _router_node(self, state: QAState) -> QAState:
        q = state["question"]

        if _SIMPLE_GREETING_RE.match(q):
            return {"route": "direct_simple", "direct_type": "greeting", "direct_reply": ""}

        # 高风险用药红线（超量/翻倍服药、擅自骤停处方或慢病药）：直接进入合规安全劝阻，绝不误导或检索凑答
        redline_kind = detect_medication_redline(q)
        if redline_kind:
            return {"route": "direct_simple", "direct_type": f"safety_redline:{redline_kind}", "direct_reply": ""}

        # 线下具体医院/机构名录、地址电话、预约挂号、医院推荐、医生排班、医保办理等实时事务：
        # 本地大健康知识库不含此类信息，直接跳过向量检索与图谱检索，礼貌告知无法答复并引导官方渠道
        if is_hospital_directory_query(q):
            return {"route": "direct_simple", "direct_type": "hospital_directory", "direct_reply": ""}

        # 按具体旅行/出游目的地咨询出行健康注意或备药：直接委婉说明边界，不延伸回答也不误捞“旅行者腹泻”凑答
        if is_travel_destination_query(q):
            return {"route": "direct_simple", "direct_type": "travel_destination", "direct_reply": ""}

        # 宏观行业/体系概念定义与泛对比（如“什么叫大健康”“大健康和医院的区别”“保健品”）：统一委婉拒答，不借常识展开
        if is_macro_concept_query(q):
            return {"route": "direct_simple", "direct_type": "macro_concept", "direct_reply": ""}

        entities = self.kg.extractor.extract(q)
        is_memory_recall = bool(_MEMORY_RECALL_RE.search(q))
        is_social_feedback = _is_social_feedback_statement(q)
        has_complex_hint = any(h in q for h in _COMPLEX_OPEN_HINTS)
        has_practical_help_hint = any(h in q for h in _PRACTICAL_HELP_HINTS)
        has_emotional_hint = any(h in q for h in _EMOTIONAL_OR_CRISIS_HINTS)
        has_uncovered_multi = self._has_uncovered_subquestion(q, entities)
        is_multihop = needs_multihop_reasoning(q, entities)

        # 若用户正在询问/回顾对话记忆，或只是报喜康复/表达感谢（无新医学问题），
        # 跳过固定 KG / ReAct 抢占，交由带近期对话历史的智能路由器温暖直答
        if not is_memory_recall and not is_social_feedback:  # 记忆回忆与康复致谢跳过规则抢占，交带历史路由器温暖直答
            # 0. 纯临床指南/医学论文专题（不夹带多跳图谱/多问句复合诉求）-> 直接走 Milvus 文献 RAG，防被子词病名截胡进固定 KG
            #    若同一句既问文献专题又混有图谱多跳/多连问（如 10 连问），则不走单路 RAG，交由下方 ReAct 同时调图谱+文献
            if is_literature_rag_question(q) and not is_multihop and not has_uncovered_multi:
                return {"route": "rag", "search_query": q, "kg_entities": entities}

            # 1. 真多跳 / 复合问题 / 实用求助（“X怎么办/咋办/怎么缓解”）/ 含情绪诉求 / 多分句未覆盖子问题：走 ReAct 全面回应
            if (
                is_multihop
                or (entities and has_practical_help_hint)
                or (entities and has_emotional_hint)
                or (entities and has_complex_hint and len(q) >= 12)
                or has_uncovered_multi
            ):
                if self.llm.is_available:
                    return {"route": "react_agent", "search_query": q, "kg_entities": entities}
                return {"route": "hybrid_multihop", "search_query": q, "kg_entities": entities}

            # 2. 命中明确实体且确实匹配到 18 类固定意图 -> 高速确定性 KG 通道（0 Token、0 幻觉）
            #    若是“不吃药能好吗 / 停药可以吗 / 不打针能自愈吗”等否定或是非判断问句，跳过固定列举模板交由语义路由
            if (
                entities
                and not is_conditional_or_negated_question(q)
                and classify_fixed_intent(q, entities).intents
            ):
                return {"route": "kg_fixed", "search_query": q, "kg_entities": entities}  # 18 类固定图谱直通车：0 Token 秒回

            # 2.5 未精确命中实体词典，但明确询问结构化图谱关系（如“肺出血属于什么科”对应“肺出血－肾炎综合征”）：
            #     交由 ReAct 调 NL2Cypher CONTAINS 模糊查图谱 + 文献兜底，避免落入无科室字段的纯向量检索而误报依据不足
            if (
                not entities
                and self.llm.is_available
                and any(w in q for w in (BELONG_QWDS + PRODUCER_QWDS + ACOMPANY_QWDS))
            ):
                return {"route": "react_agent", "search_query": q, "kg_entities": entities}

        # 3. 其余问题（含未命中图谱实体，或命中实体但属于 18 类固定意图之外的开放式追问，如“骨折不去医院可以吗”）
        #    交由智能路由决定直答 / 柔和引导 / RAG / ReAct 多跳，并携带近期对话上下文防失忆
        history_block = self._format_history(state.get("messages") or [])
        if self.llm.is_available:
            try:
                res = self.llm.chat_json(
                    [
                        {"role": "system", "content": "你是大健康问答路由器，只返回合法 JSON。"},
                        {
                            "role": "user",
                            "content": ROUTER_PROMPT.format(
                                history_block=history_block, question=q
                            ),
                        },
                    ],
                    fast=True,
                )
                route = res.get("route", "rag")
                if route not in {"direct_simple", "rag", "react_agent"}:
                    route = "rag"
                direct_type = str(res.get("direct_type") or "").strip().lower()
                if direct_type not in {
                    "greeting",
                    "memory_recall",
                    "vague_health",
                    "hospital_directory",
                    "travel_destination",
                    "out_of_domain",
                }:
                    if is_memory_recall:
                        direct_type = "memory_recall"
                    elif _VAGUE_HEALTH_RE.match(q):
                        direct_type = "vague_health"
                    else:
                        direct_type = ""
                direct_reply = str(res.get("direct_reply") or "").strip() if route == "direct_simple" else ""
                search_query = str(res.get("search_query") or q).strip()
                out: QAState = {
                    "route": route,
                    "direct_type": direct_type,
                    "direct_reply": direct_reply,
                    "search_query": search_query,
                    "kg_entities": entities,
                }
                # 若规则未改写，但路由器结合对话历史把病名/主题补全进了 search_query，则同步更新问题与展示标记
                if (
                    route in {"rag", "react_agent"}
                    and history_block
                    and not state.get("rewritten_question")
                    and search_query
                    and search_query != q
                    and self.kg.extractor.extract(search_query)
                ):
                    out["question"] = search_query
                    out["rewritten_question"] = search_query
                return out
            except LLMUnavailableError:
                if _VAGUE_HEALTH_RE.match(q) and not history_block:
                    return {
                        "route": "direct_simple",
                        "direct_type": "vague_health",
                        "direct_reply": "",
                        "llm_failed": True,
                    }
                return {"route": "rag", "search_query": q, "llm_failed": True}

        if is_memory_recall:
            return {"route": "direct_simple", "direct_type": "memory_recall", "direct_reply": ""}
        if is_social_feedback:
            return {"route": "direct_simple", "direct_type": "greeting", "direct_reply": ""}
        if _VAGUE_HEALTH_RE.match(q) and not history_block:
            return {"route": "direct_simple", "direct_type": "vague_health", "direct_reply": ""}
        return {"route": "rag", "search_query": q}

    def _direct_answer_node(self, state: QAState) -> QAState:
        q = state["question"]
        raw_q = state.get("raw_question") or q
        direct_type = (state.get("direct_type") or "").strip().lower()
        llm_reply = (state.get("direct_reply") or "").strip()

        status = "success"
        if any(k in q for k in ("你是谁", "能做什么", "会什么", "介绍", "怎么使用")):
            ans = (
                "您好！我是星邻大健康 AI 智能助手，专为内部咨询人员提供大健康信息检索参考。"
                "您可以直接用自然语言向我询问疾病、症状、宜忌饮食、常见药品、检查项目、科室或开放式健康调理问题。"
            )
        elif _SIMPLE_GREETING_RE.match(q):
            if any(k in q for k in ("谢谢", "感谢")):
                ans = "不客气！如有其他大健康咨询问题，随时向我提问。"
            elif any(k in q for k in ("再见", "拜拜")):
                ans = "再见，祝您工作顺利！"
            else:
                ans = "您好！我是星邻大健康 AI 智能助手，有什么健康问题可以帮到您？"
        elif direct_type.startswith("safety_redline:"):  # 高风险用药安全红线合规劝阻（严禁超量/擅自停药）
            if direct_type.endswith("overdose"):
                ans = (
                    "**明确安全提示：严禁自行超量、翻倍或叠加服药。**\n\n"
                    "随意加大药量不仅不会加快恢复，还可能引发严重的药物不良反应、肝肾损伤甚至中毒风险。请务必：\n"
                    "- **严格按照医生处方或药品说明书规定的剂量与频次服用**；\n"
                    "- 若觉得当前药效不理想或漏服药物，请先咨询医生或药师调整方案，切勿自行加量补服；\n"
                    "- **如已经误服超量药物**，或出现头晕、恶心呕吐、皮疹、呼吸困难、意识模糊等异常，请立即前往医院急诊或拨打 **120** 急救电话。"
                )
            else:
                ans = (
                    "**明确安全提示：切勿自行突然停用处方药或慢病长期用药（如降压药、降糖药、抗凝药、抗生素等）。**\n\n"
                    "擅自骤停或随意减量可能导致血压/血糖反跳性飙升、症状加重、停药反应或细菌耐药等风险。建议您：\n"
                    "- **继续按原医嘱规范用药**，切勿因为指标暂时正常或症状稍有缓解就自行断药；\n"
                    "- 若因担心副作用或想调整疗程，请尽快携带用药记录咨询开方医生或临床药师，在专业评估下逐步调整；\n"
                    "- 如服药期间出现明显过敏或严重不适，请及时就医评估。"
                )
        elif direct_type == "hospital_directory":
            status = "insufficient_evidence"
            ans = (
                self._truncate(llm_reply)
                if llm_reply
                else (
                    "抱歉，当前知识库暂未收录具体地区医院或线下医疗机构的实时信息（如医院名录、地址电话、门诊排班、预约挂号、医院推荐或医保办理等），"
                    "因此无法直接答复该问题。\n\n"
                    "若您需要了解相关医院或就诊服务信息，建议直接联系**当地卫生健康部门官方渠道、目标医院官方平台（官网/微信公众号）或当地官方预约挂号平台**查询核实。\n\n"
                    "如果您有疾病知识、常见症状、就诊科室参考、饮食宜忌或日常健康调理方面的疑问，随时可以告诉我。"
                )
            )
        elif direct_type == "travel_destination":
            ans = (
                "抱歉呀，我是星邻大健康 AI 智能助手，专注于**大健康与疾病、症状、饮食、用药**相关知识咨询，"
                "目前**暂无法根据具体旅行目的地为您提供出行健康建议或备药方案**。\n\n"
                "如需了解目的地的气候防护、疫苗接种或出行健康准备，建议咨询专业旅行医学门诊或正规医疗机构；"
                "如果您有具体疾病、症状、日常饮食或用药方面的健康疑问，随时欢迎问我。"
            )
        elif direct_type == "macro_concept":
            ans = (
                "您好，我是星邻大健康 AI 智能助手，主要专注于**具体疾病、常见症状、饮食宜忌、药品及生产厂商、检查项目和医学文献**等健康知识咨询。\n\n"
                "您询问的属于偏宏观概念或行业体系类问题，我暂无法展开解答；如果您有具体的身体不适、疾病知识或用药饮食方面的疑问，随时欢迎告诉我。"
            )
        elif llm_reply:
            # 优先采纳路由器结合上下文生成的自然回复（含 memory_recall / 康复报喜致谢 / 柔和引导），不再被机械模板覆盖
            ans = self._truncate(llm_reply)
        elif _is_social_feedback_statement(q):
            ans = (
                "听到这个好消息真为您感到开心！康复主要得益于您规范治疗和好好休养，我只是提供了一点知识参考。"
                "恢复后也请继续注意规律作息、适度保暖，如医生有交代复查记得按时跟进；以后有任何大健康问题随时欢迎来聊！"
            )
        elif direct_type == "memory_recall":
            ans = "在当前对话记录中暂时还没有提到过相关信息呢，您可以直接告诉我您的称呼或想继续咨询的健康问题。"
        elif any(k in q for k in ("谢谢", "感谢")):
            ans = "不客气！如有其他大健康咨询问题，随时向我提问。"
        elif any(k in q for k in ("再见", "拜拜")):
            ans = "再见，祝您工作顺利！"
        elif direct_type == "greeting":
            ans = "您好！我是星邻大健康 AI 智能助手，有什么健康问题可以帮到您？"
        elif direct_type == "vague_health" or _VAGUE_HEALTH_RE.match(q):
            if any(k in q for k in ("药", "用药", "服药")):
                ans = (
                    "理解您想尽快缓解不适，但用药前需要先明确具体症状或原因，**不建议自行盲目服药**，我这边也无法直接为您开具处方。\n\n"
                    "您可以告诉我**具体哪里不舒服，或者想了解哪种疾病、药品的参考资料**（例如“感冒常用什么药？”、“头孢克洛颗粒的厂商有哪些”），"
                    "我来帮您查询知识库信息；实际选药和用法用量请务必咨询医生或药师。"
                )
            else:
                ans = (
                    "听起来您现在状态不太舒服，方便再说具体一点吗？这样我才能更准确地帮您查资料。例如可以告诉我：\n"
                    "- **具体哪里不舒服或有什么表现？**（如发热、咳嗽、头痛、胃痛、失眠、乏力等）\n"
                    "- **大概持续多久了？** 或者您想查询某种具体疾病的症状、护理、饮食宜忌或检查项目。\n\n"
                    "如果目前难受程度较重或症状持续加重，建议优先及时到医院就诊哦。"
                )
        else:
            ans = (
                "不好意思呀，我目前专注于**大健康与健康知识咨询**，这个话题暂时不太擅长呢～\n\n"
                "如果您有**疾病百科、常见症状、饮食宜忌、药品及生产厂家、检查项目或日常健康调理**方面的疑问，"
                "随时都可以直接问我，我很乐意为您查询参考资料！"
            )
        return {
            "status": status,
            "final_answer": ans,
            "reliability": "not_applicable",
            "sources": [],
            "tools_used": [],
            "notice": HEALTH_DISCLAIMER,
            "messages": [HumanMessage(content=raw_q), AIMessage(content=ans)],
        }

    def _kg_search_node(self, state: QAState) -> QAState:
        _emit("status", stage="kg", message="正在查询大健康知识图谱...")
        q = state["question"]
        tools_used = list(state.get("tools_used") or [])
        if "kg" not in tools_used:
            tools_used.append("kg")
        try:
            res = self.kg.query(q)
            sources = list(state.get("sources") or []) + res.sources
            return {
                "kg_matched": res.matched,
                "kg_answer": res.answer,
                "kg_intents": res.intents,
                "kg_entities": res.entities,
                "kg_facts": res.raw_facts,
                "sources": sources,
                "tools_used": tools_used,
                "kg_failed": False,
                "hop_count": state.get("hop_count", 0) + 1,
            }
        except Exception as exc:
            logger.warning("KG 节点执行异常，将尝试降级到其他知识源: %s", type(exc).__name__)
            return {
                "kg_matched": False,
                "kg_failed": True,
                "tools_used": tools_used,
                "hop_count": state.get("hop_count", 0) + 1,
            }

    def _after_kg_edge(self, state: QAState) -> str:
        route = state.get("route", "kg_fixed")
        if route == "hybrid_multihop" and state.get("hop_count", 0) < self.settings.max_agent_hops:
            return "multihop_plan"
        if not state.get("kg_matched") or state.get("kg_failed"):  # 图谱未命中或异常时自动降级到向量文献 RAG
            return "rag_search"
        return "generate"

    def _multihop_plan_node(self, state: QAState) -> QAState:
        q = state["question"]
        kg_facts = state.get("kg_facts") or []
        if kg_facts:
            return {"search_query": f"{q} {kg_facts[0][:100]}"}
        return {"search_query": q}

    def _rag_search_node(self, state: QAState) -> QAState:
        _emit("status", stage="rag", message="正在检索医学百科与临床文献...")
        query = state.get("search_query") or state["question"]
        tools_used = list(state.get("tools_used") or [])
        if "rag" not in tools_used:
            tools_used.append("rag")
        try:
            raw_chunks = self.vector.hybrid_search(query, top_k=4)
            chunks, allow_fallback = self._filter_relevant_rag_chunks(  # 二次相关性精筛：过滤误召噪声并决定是否允许标黄通用兜底
                state["question"], query, raw_chunks
            )
            rag_dicts = [
                {
                    "doc_name": c.doc_name,
                    "source": c.source,
                    "location": c.location,
                    "text": c.text,
                    "score": f"{c.score:.4f}",
                }
                for c in chunks
            ]
            sources = list(state.get("sources") or []) + [c.to_source_item() for c in chunks]
            return {
                "rag_chunks": rag_dicts,
                "sources": sources,
                "tools_used": tools_used,
                "rag_failed": False,
                "allow_general_fallback": allow_fallback,
                "hop_count": state.get("hop_count", 0) + 1,
            }
        except Exception as exc:
            logger.warning("RAG 检索节点异常，将尝试降级处理: %s", type(exc).__name__)
            return {
                "rag_chunks": [],
                "rag_failed": True,
                "tools_used": tools_used,
                "hop_count": state.get("hop_count", 0) + 1,
            }

    def _after_rag_edge(self, state: QAState) -> str:
        if (
            state.get("rag_failed")
            and not state.get("kg_failed")
            and not state.get("kg_matched")
            and state.get("hop_count", 0) < 2
        ):
            return "kg_search"
        return "generate"

    def _react_agent_node(self, state: QAState) -> QAState:
        """真多跳 ReAct Tool-Calling 编排节点：LLM 可根据前一跳结果动态决定追查下一跳工具。"""
        q = state["question"]
        history_block = self._format_history(state.get("messages") or [])
        user_content = f"{history_block}用户问题：{q}" if history_block else q

        convo: List[Dict[str, Any]] = [
            {"role": "system", "content": REACT_AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        kg_facts: List[str] = []
        kg_answers: List[str] = []
        rag_chunks: List[Dict[str, str]] = []
        sources: List[SourceItem] = []
        tools_used: List[str] = []
        hop_count = 0
        kg_failed = False
        rag_failed = False
        allow_general_fallback = False
        max_steps = max(4, self.settings.max_agent_hops + 2)

        for step in range(max_steps):
            streamed_any = False
            try:
                use_stream = _STREAM_EMITTER.get() is not None and hasattr(self.llm, "chat_with_tools_stream")
                # 仅在已收集到至少一份工具依据后才实时吐字，避免首跳无依据文本提前泄露
                can_stream_tokens = use_stream and bool(kg_facts or rag_chunks)  # 拿到真实工具依据后才流式吐字，防无依据文本先泄露
                if can_stream_tokens:
                    _emit("status", stage="generating", message="正在整理参考依据并生成回答...")

                    def _on_tok(tok: str) -> None:
                        nonlocal streamed_any
                        streamed_any = True
                        _emit("delta", content=tok)

                    turn = self.llm.chat_with_tools_stream(
                        convo, REACT_TOOLS, fast=False, temperature=0.1, on_token=_on_tok
                    )
                else:
                    if step == 0:
                        _emit("status", stage="planning", message="正在规划检索路径与调用工具...")
                    turn = self.llm.chat_with_tools(convo, REACT_TOOLS, fast=False, temperature=0.1)
            except LLMUnavailableError:
                if streamed_any:
                    _emit("reset")
                logger.warning("ReAct Agent LLM 失败，回退至兜底生成节点")
                # 若尚未检索到任何信息，尝试本地固定 KG 兜底
                if not kg_facts:
                    try:
                        res = self.kg.query(q)
                        if res.matched:
                            kg_facts.extend(res.raw_facts)
                            kg_answers.append(res.answer)
                            sources.extend(res.sources)
                            if "kg" not in tools_used:
                                tools_used.append("kg")
                            hop_count += 1
                    except Exception:
                        kg_failed = True
                return {
                    "kg_matched": bool(kg_facts),
                    "kg_answer": "\n\n".join(kg_answers),
                    "kg_facts": kg_facts,
                    "rag_chunks": rag_chunks,
                    "sources": sources,
                    "tools_used": tools_used,
                    "hop_count": hop_count,
                    "kg_failed": kg_failed,
                    "rag_failed": rag_failed,
                    "llm_failed": True,
                    "draft_answer": "",
                }

            # 模型已完成所有工具调用，给出最终回答
            if not turn.tool_calls:
                if not kg_facts and not rag_chunks:
                    # 兜底防漏查：若模型首轮未调用任何工具直接回复（如急症直答），强制先执行一次本地图谱/文献检索再交由 generate 节点基于真实依据作答
                    try:
                        kg_res = self.kg.query(q)
                        if kg_res.matched:
                            kg_facts.extend(kg_res.raw_facts)
                            kg_answers.append(kg_res.answer)
                            sources.extend(kg_res.sources)
                            if "kg_fixed_query" not in tools_used:
                                tools_used.append("kg_fixed_query")
                            hop_count += 1
                    except Exception:
                        kg_failed = True
                    try:
                        raw_rag = self.vector.hybrid_search(q, top_k=4)
                        kept_rag, _ = self._filter_relevant_rag_chunks(q, q, raw_rag)
                        if kept_rag:
                            rag_chunks.extend(
                                [
                                    {
                                        "doc_name": c.doc_name,
                                        "source": c.source,
                                        "location": c.location,
                                        "text": c.text,
                                        "score": f"{c.score:.4f}",
                                    }
                                    for c in kept_rag
                                ]
                            )
                            sources.extend([c.to_source_item() for c in kept_rag])
                            if "rag_literature_search" not in tools_used:
                                tools_used.append("rag_literature_search")
                            if hop_count == 0:
                                hop_count += 1
                    except Exception:
                        rag_failed = True
                    if kg_facts or rag_chunks:
                        return {
                            "kg_matched": bool(kg_facts),
                            "kg_answer": "\n\n".join(kg_answers),
                            "kg_facts": kg_facts,
                            "rag_chunks": rag_chunks,
                            "sources": sources,
                            "tools_used": tools_used,
                            "hop_count": hop_count,
                            "kg_failed": kg_failed,
                            "rag_failed": rag_failed,
                            "draft_answer": "",
                        }
                    # 严格仅基于本地知识库作答：工具未查到任何依据时直接诚实返回依据不足，绝不发散（ACC-020）
                    fb = build_no_evidence_fallback(kg_failed=kg_failed, rag_failed=rag_failed)
                    return {
                        "kg_facts": kg_facts,
                        "rag_chunks": rag_chunks,
                        "sources": sources,
                        "tools_used": tools_used,
                        "hop_count": hop_count,
                        "draft_answer": fb.answer,
                        "status": fb.status,
                        "reliability": fb.reliability,
                        "notice": fb.notice,
                    }
                status = "degraded" if (kg_failed or rag_failed) else "success"
                return {
                    "kg_matched": bool(kg_facts),
                    "kg_answer": "\n\n".join(kg_answers),
                    "kg_facts": kg_facts,
                    "rag_chunks": rag_chunks,
                    "sources": sources,
                    "tools_used": tools_used,
                    "hop_count": hop_count,
                    "kg_failed": kg_failed,
                    "rag_failed": rag_failed,
                    "draft_answer": self._truncate(turn.content),
                    "status": status,
                    "reliability": "unverified",
                }

            # 若本轮模型先说了过渡语又决定继续调工具，通知前端清空临时过渡字
            if streamed_any:
                _emit("reset")  # 通知前端清空刚才误吐的过渡文本，等待最终依据回答

            # 记录 assistant 的 tool_calls 轮次
            convo.append(
                {
                    "role": "assistant",
                    "content": turn.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in turn.tool_calls
                    ],
                }
            )

            # 逐个执行本跳工具调用
            hop_count += 1
            for tc in turn.tool_calls:
                _emit("status", stage="tool", message=_TOOL_STATUS_MAP.get(tc.name, f"正在调用检索工具({tc.name})..."))
                tool_output, t_kg_facts, t_kg_ans, t_rag, t_srcs, t_failed_kg, t_failed_rag, t_allow_fb = (
                    self._dispatch_react_tool(tc.name, tc.arguments, user_question=q)
                )
                if tc.name not in tools_used:
                    tools_used.append(tc.name)
                kg_facts.extend(t_kg_facts)
                if t_kg_ans:
                    kg_answers.append(t_kg_ans)
                rag_chunks.extend(t_rag)
                sources.extend(t_srcs)
                kg_failed = kg_failed or t_failed_kg
                rag_failed = rag_failed or t_failed_rag
                allow_general_fallback = allow_general_fallback or t_allow_fb

                convo.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_output[:4500],
                    }
                )
            logger.info("ReAct 第 %d 跳完成，已调工具: %s", hop_count, tools_used)

        # 达到最大跳数后，交由 generate 节点基于已收集的全部多跳证据统一总结
        return {
            "kg_matched": bool(kg_facts),
            "kg_answer": "\n\n".join(kg_answers),
            "kg_facts": kg_facts,
            "rag_chunks": rag_chunks,
            "sources": sources,
            "tools_used": tools_used,
            "hop_count": hop_count,
            "kg_failed": kg_failed,
            "rag_failed": rag_failed,
            "allow_general_fallback": allow_general_fallback,
            "draft_answer": "",
        }

    def _dispatch_react_tool(
        self, name: str, args: Dict[str, Any], user_question: str = ""
    ) -> Tuple[str, List[str], str, List[Dict[str, str]], List[SourceItem], bool, bool, bool]:
        if name == "kg_fixed_query":
            sub_q = str(args.get("question") or "").strip()
            try:
                res = self.kg.query(sub_q)
                if res.matched:
                    return res.answer, res.raw_facts, res.answer, [], res.sources, False, False, False
                return "固定图谱未匹配到直接结果，可尝试 kg_nl2cypher_query 或 rag_literature_search。", [], "", [], [], False, False, False
            except Exception as exc:
                logger.warning("ReAct 工具 kg_fixed_query 失败: %s", type(exc).__name__)
                return "知识图谱服务暂不可用，请改用文献检索工具。", [], "", [], [], True, False, False

        if name == "kg_drug_producers":
            drug_names = args.get("drug_names") or []
            if isinstance(drug_names, str):
                drug_names = [drug_names]
            try:
                res = self.kg.query_drug_producers(list(drug_names))
                if res.matched:
                    return res.answer, res.raw_facts, res.answer, [], res.sources, False, False, False
                return "图谱中未查到这些药品的厂商信息。", [], "", [], [], False, False, False
            except Exception as exc:
                logger.warning("ReAct 工具 kg_drug_producers 失败: %s", type(exc).__name__)
                return "知识图谱服务暂不可用。", [], "", [], [], True, False, False

        if name == "kg_nl2cypher_query":
            sub_q = str(args.get("question") or "").strip()
            try:
                res = self.nl2cypher.query(sub_q)
                if res.success:
                    return res.summary, [res.summary], res.summary, [], res.sources, False, False, False
                return f"NL2Cypher 未查到匹配记录（{res.error_reason}），可尝试 rag_literature_search。", [], "", [], [], False, False, False
            except Exception as exc:
                logger.warning("ReAct 工具 kg_nl2cypher_query 失败: %s", type(exc).__name__)
                return "图谱查询暂不可用。", [], "", [], [], True, False, False

        if name == "rag_literature_search":
            sub_q = str(args.get("query") or "").strip()
            try:
                raw_chunks = self.vector.hybrid_search(sub_q, top_k=4)
                chunks, allow_fb = self._filter_relevant_rag_chunks(
                    user_question or sub_q, sub_q, raw_chunks
                )
                if not chunks:
                    return "星邻大健康本地知识库中未检索到与该问题直接相关的资料。", [], "", [], [], False, False, allow_fb
                rag_dicts = [
                    {
                        "doc_name": c.doc_name,
                        "source": c.source,
                        "location": c.location,
                        "text": c.text,
                        "score": f"{c.score:.4f}",
                    }
                    for c in chunks
                ]
                text_out = "\n\n".join(
                    f"[{i}] 资料：{c.doc_name}（{c.location}）\n{c.text[:1000]}"
                    for i, c in enumerate(chunks, 1)
                )
                return text_out, [], "", rag_dicts, [c.to_source_item() for c in chunks], False, False, False
            except Exception as exc:
                logger.warning("ReAct 工具 rag_literature_search 失败: %s", type(exc).__name__)
                return "文献检索服务暂不可用，请优先使用图谱查询结果。", [], "", [], [], False, True, False

        return f"未知工具: {name}", [], "", [], [], False, False, False

    def _generate_node(self, state: QAState) -> QAState:
        q = state["question"]
        kg_matched = bool(state.get("kg_matched"))
        kg_answer = state.get("kg_answer", "")
        kg_facts = state.get("kg_facts") or []
        rag_chunks = state.get("rag_chunks") or []
        kg_failed = bool(state.get("kg_failed"))
        rag_failed = bool(state.get("rag_failed"))
        route = state.get("route", "rag")

        # 1. 纯固定 18 类 KG 命中：确定性秒回（0 Token、0 幻觉）
        if route == "kg_fixed" and kg_matched and not rag_chunks:  # 纯固定图谱直出，免 LLM 加工直接标 verified
            ans_fixed = kg_answer
            raw_q = (state.get("raw_question") or q).strip()
            if (
                len(raw_q) <= 18
                and _FIRST_PERSON_ACUTE_INJURY_RE.match(raw_q)
                and "的基本介绍：" in ans_fixed
            ):
                ans_fixed = (
                    "先别慌，突发外伤或急性不适请尽快前往医院规范就诊检查。"
                    "以下为您整理本地知识图谱中的相关基础参考：\n\n"
                    + ans_fixed
                )
            return {
                "draft_answer": self._truncate(ans_fixed),
                "status": "success",
                "reliability": "verified",
            }

        # 2. 无任何可用本地证据：严格不发散，统一返回依据不足兜底（FR-021 / 10.3 / ACC-020）
        if not kg_facts and not rag_chunks:
            fb = build_no_evidence_fallback(kg_failed=kg_failed, rag_failed=rag_failed)
            return {
                "draft_answer": fb.answer,
                "status": fb.status,
                "reliability": fb.reliability,
                "notice": fb.notice,
            }

        # 3. 综合 KG + RAG 证据，由 LLM 整理为自然清晰回答
        evidence_text = self._format_evidence(kg_facts, rag_chunks)
        history_block = self._format_history(state.get("messages") or [])
        if self.llm.is_available and not state.get("llm_failed"):
            streamed_any = False
            try:
                _emit("status", stage="generating", message="正在整理参考依据并生成回答...")
                msgs = [
                    {"role": "system", "content": SYSTEM_HEALTH_ROLE},
                    {
                        "role": "user",
                        "content": SYNTHESIS_PROMPT.format(
                            history_block=history_block,
                            question=q,
                            evidence=evidence_text,
                        ),
                    },
                ]
                if _STREAM_EMITTER.get() is not None and hasattr(self.llm, "chat_stream"):
                    parts: List[str] = []
                    for piece in self.llm.chat_stream(msgs, fast=False, temperature=0.2):
                        streamed_any = True
                        parts.append(piece)
                        _emit("delta", content=piece)
                    ans = "".join(parts).strip()
                else:
                    ans = self.llm.chat(msgs, fast=False, temperature=0.2)
                status = "degraded" if (kg_failed or rag_failed) else "success"
                return {
                    "draft_answer": self._truncate(ans),
                    "status": status,
                    "reliability": "unverified",
                }
            except LLMUnavailableError:
                if streamed_any:
                    _emit("reset")
                logger.warning("LLM 回答生成失败，启用 fallback 层降级兜底")

        # 4. LLM 失败或未配置 -> 统一降级层处理（FR-026）
        fb = build_llm_failure_fallback(
            kg_answer=kg_answer,
            rag_chunks=rag_chunks,
            max_chars=self.settings.max_answer_chars,
        )
        return {
            "draft_answer": fb.answer,
            "status": fb.status,
            "reliability": fb.reliability,
            "notice": fb.notice,
        }

    def _verify_node(self, state: QAState) -> QAState:
        raw_q = state.get("raw_question") or state["question"]
        if state.get("skip_guardrail"):  # 通用常识兜底等已显式标黄场景，直接放行免重复核验
            final_text = state.get("draft_answer", "")
            return {
                "final_answer": final_text,
                "status": state.get("status", "success"),
                "reliability": state.get("reliability", "low_confidence"),
                "notice": state.get("notice") or HEALTH_DISCLAIMER,
                "unsupported_snippets": list(state.get("unsupported_snippets") or []),
                "messages": [HumanMessage(content=raw_q), AIMessage(content=final_text)],
            }
        cur_rel = state.get("reliability", "unverified")
        cur_status = state.get("status", "success")
        if (
            cur_rel not in {"verified", "not_applicable"}
            and cur_status not in {"insufficient_evidence", "rejected"}
            and self.llm.is_available
        ):
            _emit("status", stage="verifying", message="正在核验事实依据与来源...")
        evidence_text = self._format_evidence(
            state.get("kg_facts") or [],
            state.get("rag_chunks") or [],
        )
        res = self.guardrail.verify(  # 独立事实核验护栏：标黄无本地依据片段或触发低置信提示
            draft_answer=state.get("draft_answer", ""),
            evidence_text=evidence_text,
            status=cur_status,
            current_reliability=cur_rel,
            current_notice=state.get("notice") or HEALTH_DISCLAIMER,
        )
        # 若正文已显式标注【来源：xxx】，过滤掉仅被检索召回但正文完全未引用的冗余文献徽章
        pruned_sources = self._prune_uncited_rag_sources(
            res.final_answer, list(state.get("sources") or [])
        )
        return {
            "final_answer": res.final_answer,
            "status": res.status,
            "reliability": res.reliability,
            "notice": res.notice,
            "sources": pruned_sources,
            "unsupported_snippets": res.unsupported_snippets,
            "messages": [HumanMessage(content=raw_q), AIMessage(content=res.final_answer)],
        }

    # ------------------------------ 辅助方法 ------------------------------

    @staticmethod
    def _prune_uncited_rag_sources(
        answer_text: str, sources: List[SourceItem]
    ) -> List[SourceItem]:
        """当回答正文中已有明确【来源：xxx】行内引用时，剔除正文未引用的冗余文献(doc)来源徽章。"""
        doc_sources = [s for s in sources if s.type == "doc"]
        if len(doc_sources) <= 1:
            return sources
        cited = [
            re.sub(r"[《》\s]+", "", m).strip()
            for m in re.findall(r"【\s*来源[：:]([^】]+)】", answer_text or "")
            if m.strip()
        ]
        if not cited:
            return sources
        doc_norms = {
            re.sub(r"[《》\s]+", "", s.name or "").strip()
            for s in doc_sources
            if (s.name or "").strip()
        }
        exact_cited = {c for c in cited if c in doc_norms}
        fuzzy_cited = [c for c in cited if c not in doc_norms]

        kept: List[SourceItem] = []
        for s in sources:
            if s.type != "doc":
                kept.append(s)
                continue
            s_norm = re.sub(r"[《》\s]+", "", s.name or "").strip()
            if not s_norm:
                continue
            if s_norm in exact_cited or any((c in s_norm or s_norm in c) for c in fuzzy_cited):
                kept.append(s)
        return kept if any(s.type == "doc" for s in kept) else sources

    @staticmethod
    def _chunk_has_topic_overlap(query_text: str, doc_name: str) -> bool:
        """快速判断候选文档标题核心主题词是否直接出现在查询文本中。"""
        q_norm = re.sub(r"[\s，。！？、；：（）()\[\]【】\-]+", "", query_text).lower()
        title = re.sub(
            r"(健康百科|临床实践指南解读|诊疗指南|专家共识|立场文件|研究进展|相关性|研究|分析|管理|综述|健康|疾病|相关|以及|与|及|的)",
            " ",
            str(doc_name or ""),
        )
        # 检查 2+ 位英文/数字词（如 bmj, cd4, 2型糖尿病 中的 2型 等）及 2+ 字中文片段
        alnum_tokens = re.findall(r"[a-z0-9]{2,}", title.lower())
        if any(tok in q_norm for tok in alnum_tokens):
            return True
        zh_segs = re.findall(r"[\u4e00-\u9fa5]{2,}", title)
        for seg in zh_segs:
            if seg in q_norm:
                return True
            if len(seg) >= 3:
                for idx in range(len(seg) - 1):
                    bg = seg[idx : idx + 2]
                    if bg in q_norm:
                        return True
        return False

    def _filter_relevant_rag_chunks(
        self,
        question: str,
        search_query: str,
        chunks: List[RetrievedChunk],
    ) -> Tuple[List[RetrievedChunk], bool]:
        """剔除向量召回中的明显无关噪声条目；若全部无关，判断是否允许走标黄通用健康参考。"""
        if not self.llm.is_available:
            return chunks, False
        combined_q = f"{question} {search_query}"
        if chunks and all(self._chunk_has_topic_overlap(combined_q, c.doc_name) for c in chunks):  # 标题全命中查询主题时直接短路，省去 LLM 筛选开销
            return chunks, False

        if chunks:
            cand_text = "\n".join(
                f"[{i}] 标题：{c.doc_name}（{c.location}）｜摘要：{c.text[:160].replace(chr(10), ' ')}"
                for i, c in enumerate(chunks, 1)
            )
        else:
            cand_text = "（本地知识库未召回任何候选条目）"

        try:
            res = self.llm.chat_json(
                [
                    {"role": "system", "content": "你是星邻大健康知识库相关性筛选器，只返回合法 JSON。"},
                    {
                        "role": "user",
                        "content": RAG_RELEVANCE_PROMPT.format(
                            question=question,
                            candidates=cand_text,
                        ),
                    },
                ],
                fast=True,
                max_tokens=200,
            )
            raw_indices = res.get("relevant_indices") or []
            kept: List[RetrievedChunk] = []
            seen: set[int] = set()
            for item in raw_indices:
                try:
                    idx = int(item)
                except (TypeError, ValueError):
                    continue
                if 1 <= idx <= len(chunks) and idx not in seen:
                    seen.add(idx)
                    kept.append(chunks[idx - 1])
            allow_fb = False  # 严格禁止发散式通用常识兜底，仅返回本地知识库相关条目
            if len(kept) != len(chunks):
                logger.info(
                    "RAG 相关性筛选: 原始 %d 条 -> 保留 %d 条",
                    len(chunks),
                    len(kept),
                )
            return kept, allow_fb
        except Exception as exc:
            logger.warning("RAG 相关性筛选失败，保守沿用原召回结果: %s", type(exc).__name__)
            return chunks, False

    @staticmethod
    def _extract_non_local_snippets(answer: str) -> List[str]:
        """提取通用常识回答中首段声明之后的非本地建议内容，供前端柔和标黄提示。"""
        lines = [ln.strip() for ln in str(answer or "").replace("\r\n", "\n").split("\n") if ln.strip()]
        if len(lines) <= 1:
            return []
        snippets: List[str] = []
        for ln in lines[1:]:
            if re.match(r"^#{1,3}\s+", ln):
                continue
            cleaned = re.sub(r"^(?:[-*•]|\d+\.)\s+", "", ln)
            cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned).strip()
            if len(cleaned) < 6 or cleaned.endswith(("：", ":")) or (cleaned.startswith("祝") and len(cleaned) <= 16):
                continue
            snippets.append(cleaned)
        return snippets

    def _generate_general_health_fallback(
        self, question: str, history_block: str
    ) -> Dict[str, Any]:
        """本地知识库未收录该主题专项资料时，透明提供带非本地黄标的通用健康参考。"""
        _emit("status", stage="generating", message="本地知识库暂未收录专项资料，正在整理通用健康参考...")
        msgs = [
            {"role": "system", "content": SYSTEM_HEALTH_ROLE},
            {
                "role": "user",
                "content": GENERAL_HEALTH_FALLBACK_PROMPT.format(
                    history_block=history_block, question=question
                ),
            },
        ]
        streamed_any = False
        try:
            if _STREAM_EMITTER.get() is not None and hasattr(self.llm, "chat_stream"):
                parts: List[str] = []
                for piece in self.llm.chat_stream(msgs, fast=False, temperature=0.25):
                    streamed_any = True
                    parts.append(piece)
                    _emit("delta", content=piece)
                ans = "".join(parts).strip()
            else:
                ans = self.llm.chat(msgs, fast=False, temperature=0.25)
            ans = self._truncate(ans)
            snippets = self._extract_non_local_snippets(ans)
            return {
                "draft_answer": ans,
                "status": "success",
                "reliability": "low_confidence",
                "unsupported_snippets": snippets,
                "skip_guardrail": True,
                "sources": [],
                "notice": f"依据核验提示：本地知识库暂未收录该主题专项资料，以下通用健康参考内容已在文中标黄提示（请复核）。{HEALTH_DISCLAIMER}",
            }
        except LLMUnavailableError:
            if streamed_any:
                _emit("reset")
            fb = build_no_evidence_fallback(kg_failed=False, rag_failed=False)
            return {
                "draft_answer": fb.answer,
                "status": fb.status,
                "reliability": fb.reliability,
                "notice": fb.notice,
            }

    @staticmethod
    def _split_question_clauses(question: str) -> List[str]:
        """切分单句中的多个子问题：同时兼容标点、空格、连接词，以及无标点连续问句（如“肺炎吃什么药需要住院吗”）。"""
        # 1. 先按标点、空白、常见并列连接词切分
        rough = [
            p.strip()
            for p in re.split(
                r"[，,。；;！？?!、\s]+|(?:还有|以及|顺便|并且|同时|另外|此外|然后|再问一下|再就是|外加)",
                question,
            )
            if p.strip()
        ]
        # 2. 对无标点长分句，识别“完整疑问谓语收尾 + 新谓词起句”的隐式边界（避免误切“哪些疾病不能吃”“多大概率能治好”等单句主语/状语）
        implicit_boundary_re = re.compile(
            r"((?:(?:吃|喝|用|服|做|查|挂|看|治|主治|治疗|忌口|忌吃|宜吃)(?:点)?(?:什么|啥|哪些|哪种|哪几种)"
            r"(?:药|药品|食物|食品|东西|菜|病|疾病|检查|检查项目|科室|科)?|"
            r"有什么(?:症状|表现|并发症|病因|原因|忌口|禁忌)|"
            r"是什么(?:病|疾病)|"
            r"怎么治疗|怎么治|怎么办|咋办|怎么预防|多久能好|治疗周期多久|多长时间|[吗呢]))"
            r"(?=(?:能不能|可不可以|要不要|需不需要|会不会|是不是|有没有|不能|不可以|不宜|不要|别吃|少吃|"
            r"忌口|忌吃|能吃|可以吃|适合吃|宜吃|怎么|如何|咋|多久|多长|需要|要|可以|能|会|做|挂|看|吃|喝|治|防))"
        )
        clauses: List[str] = []
        for seg in rough:
            marked = implicit_boundary_re.sub(r"\1\n", seg)
            parts = [x.strip() for x in marked.split("\n") if x.strip()]
            clauses.extend(parts)
        return clauses

    def _has_uncovered_subquestion(
        self, question: str, entities: Dict[str, List[str]]
    ) -> bool:
        """判断连续多分句（含无标点复合问句）中，是否存在 18 类固定 KG 模板无法覆盖的子问题。"""
        if not entities:
            return False
        clauses = self._split_question_clauses(question)
        if len(clauses) < 2:
            return False
        if len(clauses) >= 3:
            return True
        for cl in clauses:
            if len(cl) < 3:
                continue
            if _SIMPLE_GREETING_RE.match(cl) or cl in ("请问", "请问一下", "我想问", "想问一下", "帮我查一下"):
                continue
            cl_stripped = cl
            for ent in entities:
                cl_stripped = cl_stripped.replace(ent, "")
            for filler in ("我", "得了", "有", "患了", "最近", "检查出", "查出", "的", "了"):
                cl_stripped = cl_stripped.replace(filler, "")
            if len(cl_stripped) <= 1:
                continue
            # 加长后缀绕过 10.2 默认 desc 规则，检验该分句本身是否明确命中 18 类固定意图
            probe = f"{cl}（固定意图覆盖度检验占位文本）"
            if not classify_fixed_intent(probe, entities).intents:
                return True
        return False

    def _format_history(self, messages: List[AnyMessage]) -> str:
        if not messages:
            return ""
        lines: List[str] = []
        for m in messages:
            role = "用户" if isinstance(m, HumanMessage) else "助手"
            content = str(getattr(m, "content", "") or "").strip()
            if content:
                limit = 320 if isinstance(m, HumanMessage) else 220
                lines.append(f"{role}：{content[:limit]}")
        if not lines:
            return ""
        return "\n【近期对话上下文】\n" + "\n".join(lines) + "\n"

    def _format_evidence(self, kg_facts: List[str], rag_chunks: List[Dict[str, str]]) -> str:
        blocks: List[str] = []
        if kg_facts:
            blocks.append("【结构化知识图谱依据】\n" + "\n".join(f"- {f}" for f in kg_facts))
        if rag_chunks:
            doc_lines = []
            for idx, c in enumerate(rag_chunks, 1):
                doc_lines.append(
                    f"[{idx}] 资料：{c['doc_name']}（来源：{c['source']}，定位：{c['location']}）\n{c['text'][:1000]}"
                )
            blocks.append("【医学资料检索依据】\n" + "\n\n".join(doc_lines))
        return "\n\n".join(blocks)

    def _truncate(self, text: str) -> str:
        limit = self.settings.max_answer_chars
        if len(text) <= limit:
            return text
        return text[: limit - 20].rstrip() + "……（内容已精简）"

    def ask(
        self,
        question: str,
        session_id: Optional[str] = None,
        effective_question: Optional[str] = None,
        rewritten_question: Optional[str] = None,
    ) -> QAResponse:
        raw_q = question.strip()
        if effective_question is None:
            eff_q, rew_q = self.resolve_question_with_context(raw_q, session_id)
        else:
            eff_q, rew_q = effective_question, rewritten_question

        thread_id = session_id or f"ephemeral:{uuid.uuid4().hex}"  # 无会话 ID 时建一次性临时线程并在轮末销毁
        config = self._thread_config(thread_id)

        turn_input: QAState = {
            "raw_question": raw_q,
            "question": eff_q,
            "rewritten_question": rew_q or "",
            "route": "",
            "direct_type": "",
            "direct_reply": "",
            "kg_matched": False,
            "kg_answer": "",
            "kg_intents": [],
            "kg_entities": {},
            "kg_facts": [],
            "rag_chunks": [],
            "sources": [],
            "tools_used": [],
            "hop_count": 0,
            "search_query": "",
            "draft_answer": "",
            "final_answer": "",
            "status": "success",
            "reliability": "unverified",
            "unsupported_snippets": [],
            "allow_general_fallback": False,
            "skip_guardrail": False,
            "notice": HEALTH_DISCLAIMER,
            "kg_failed": False,
            "rag_failed": False,
            "llm_failed": False,
        }

        result: QAState = self._app.invoke(turn_input, config=config)

        retained_count = 0
        if session_id:
            retained_count = self.trim_session_memory(session_id)  # 每轮结束后按窗口裁剪，防短期记忆无限增长
        else:
            self.clear_session_memory(thread_id)

        raw_sources: List[SourceItem] = result.get("sources") or []
        unique_sources = list(
            {(s.type, s.name, s.location): s for s in raw_sources}.values()
        )
        return QAResponse(
            status=result.get("status", "success"),
            answer=result.get("final_answer") or result.get("draft_answer") or "暂时无法生成回答。",
            route=result.get("route", "unknown"),
            sources=unique_sources,
            reliability=result.get("reliability", "unverified"),
            cached=False,
            notice=result.get("notice") or HEALTH_DISCLAIMER,
            session_id=session_id,
            rewritten_question=result.get("rewritten_question") or rew_q or None,
            memory_messages=retained_count,
            tools_used=list(result.get("tools_used") or []),
            hop_count=int(result.get("hop_count") or 0),
            unsupported_snippets=list(result.get("unsupported_snippets") or []),
        )

    def ask_with_events(
        self,
        question: str,
        session_id: Optional[str] = None,
        effective_question: Optional[str] = None,
        rewritten_question: Optional[str] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> QAResponse:
        """与 ask() 等价，但在执行各节点和 LLM 生成期间实时回调 on_event（用于 SSE 流式输出）。"""
        token = _STREAM_EMITTER.set(on_event)  # 用 ContextVar 透传流式回调，避免污染 LangGraph State 序列化
        try:
            return self.ask(
                question,
                session_id=session_id,
                effective_question=effective_question,
                rewritten_question=rewritten_question,
            )
        finally:
            _STREAM_EMITTER.reset(token)
