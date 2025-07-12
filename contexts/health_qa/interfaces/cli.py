"""命令行交互入口（CLI Interface）：方便无浏览器环境下直接测试问答与短期记忆。

用法：uv run python -m djk.contexts.health_qa.interfaces.cli
"""

from __future__ import annotations

import uuid

from contexts.health_qa.application.agent import HealthQAAgent
from contexts.health_qa.domain.entity_extractor import EntityExtractor
from contexts.health_qa.domain.fact_guardrail import FactGuardrail
from contexts.health_qa.domain.kg_service import KGQAService
from contexts.health_qa.domain.nl2cypher import NL2CypherService
from contexts.health_qa.infrastructure.llm_adapter import OpenAILLMAdapter
from contexts.health_qa.infrastructure.milvus_adapter import MilvusVectorAdapter
from contexts.health_qa.infrastructure.neo4j_adapter import Neo4jGraphAdapter
from core.config import get_settings


def main() -> None:
    cfg = get_settings()
    graph = Neo4jGraphAdapter(cfg)
    extractor = EntityExtractor.from_port_or_file(graph, cfg.medical_data_path)  # 优先从图库拉词表，离线自动回退本地 JSON
    kg = KGQAService(graph, extractor)
    vector = MilvusVectorAdapter(cfg)
    llm = OpenAILLMAdapter(cfg)
    agent = HealthQAAgent(
        kg_service=kg,
        vector_port=vector,
        llm_port=llm,
        nl2cypher_service=NL2CypherService(graph, llm),
        fact_guardrail=FactGuardrail(llm, max_answer_chars=cfg.max_answer_chars),
        settings=cfg,
    )

    session_id = f"cli_{uuid.uuid4().hex[:8]}"  # 每次运行生成独立会话 ID，驱动短期记忆
    print("星邻大健康 AI 智能助手（CLI 模式，输入 /reset 清空记忆，输入 exit 退出）")
    try:
        while True:
            q = input("\n你: ").strip()
            if not q:
                continue
            if q.lower() in {"exit", "quit", "q"}:
                break
            if q == "/reset":
                agent.clear_session_memory(session_id)  # 手动清空当前会话记忆窗口
                print("系统: 短期记忆已清空。")
                continue
            resp = agent.ask(q, session_id=session_id)
            print(f"\n助手 [{resp.status} | route={resp.route} | hops={resp.hop_count} | tools={resp.tools_used} | {resp.reliability}]:")
            print(resp.answer)
            if resp.sources:
                src_str = "；".join(f"[{s.type}] {s.name}({s.location})" for s in resp.sources[:4])
                print(f"参考依据: {src_str}")
    finally:
        graph.close()  # 退出时释放 Neo4j 连接池


if __name__ == "__main__":
    main()
