"""星邻大健康 AI 智能助手 FastAPI 装配入口（Composition Root）。

负责将 infrastructure 具体适配器注入 domain 端口协议和 application 编排层。
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from contexts.health_qa.application.agent import HealthQAAgent
from contexts.health_qa.domain.entity_extractor import EntityExtractor
from contexts.health_qa.domain.fact_guardrail import FactGuardrail
from contexts.health_qa.domain.kg_service import KGQAService
from contexts.health_qa.domain.nl2cypher import NL2CypherService
from contexts.health_qa.infrastructure.llm_adapter import OpenAILLMAdapter
from contexts.health_qa.infrastructure.milvus_adapter import MilvusVectorAdapter
from contexts.health_qa.infrastructure.neo4j_adapter import Neo4jGraphAdapter
from contexts.health_qa.infrastructure.redis_cache_adapter import RedisCacheAdapter
from contexts.health_qa.interfaces.routes import router
from core.config import Settings, get_settings
from core.logging import logger
from schemas.qa import HEALTH_DISCLAIMER

STATIC_DIR = (
    Path(__file__).resolve().parent
    / "contexts"
    / "health_qa"
    / "interfaces"
    / "static"
)
STATIC_INDEX = STATIC_DIR / "index.html"
STATIC_FAVICON = STATIC_DIR / "favicon.png"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # FastAPI 生命周期：启动时装配各适配器，关闭时释放连接与文件锁
        logger.info("正在启动星邻大健康 AI 智能助手（Clean Architecture / Ports & Adapters）...")
        # Infrastructure 适配器实例化
        graph_adapter = Neo4jGraphAdapter(cfg)
        try:
            graph_adapter.ensure_name_indexes()  # 启动时确保 7 类实体 name 索引存在，加速图谱查询
        except Exception as exc:
            logger.warning("启动时检查 Neo4j 索引失败（降级继续启动）: %s", type(exc).__name__)

        vector_adapter = MilvusVectorAdapter(cfg)  # 本地 Milvus Lite / 远程 Standalone 向量适配器
        llm_adapter = OpenAILLMAdapter(cfg)  # OpenAI 兼容大模型客户端（DeepSeek）
        cache_adapter = RedisCacheAdapter(cfg)  # 会话隔离 Redis 缓存 + Singleflight 并发合并

        # Domain 领域服务装配（依赖注入 Ports）
        extractor = EntityExtractor.from_port_or_file(graph_adapter, cfg.medical_data_path)  # 4.4 万实体内存前缀树
        kg_service = KGQAService(graph_adapter, extractor)
        nl2cypher_service = NL2CypherService(graph_adapter, llm_adapter)
        fact_guardrail = FactGuardrail(llm_adapter, max_answer_chars=cfg.max_answer_chars)  # 三级事实核验护栏

        # Application 编排层装配
        agent = HealthQAAgent(  # LangGraph 状态机总调度（只依赖抽象端口，解耦底层 SDK）
            kg_service=kg_service,
            vector_port=vector_adapter,
            llm_port=llm_adapter,
            nl2cypher_service=nl2cypher_service,
            fact_guardrail=fact_guardrail,
            settings=cfg,
        )

        app.state.settings = cfg
        app.state.neo4j = graph_adapter
        app.state.kg = kg_service
        app.state.rag = vector_adapter
        app.state.llm = llm_adapter
        app.state.agent = agent
        app.state.cache = cache_adapter
        logger.info("星邻大健康 AI 智能助手启动完成！")
        yield
        vector_adapter.close()  # 释放本地 Milvus Lite 目录文件锁，避免下次启动报锁冲突
        graph_adapter.close()  # 释放 Neo4j 连接池
        logger.info("星邻大健康 AI 智能助手已安全关闭。")

    app = FastAPI(
        title="星邻大健康 AI 智能助手",
        description="面向大健康企业内部咨询人员的 KG + RAG + ReAct Agent 智能问答辅助服务",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception("全局异常捕获: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "answer": "服务暂时不可用，请稍后重试。",
                "route": "error",
                "sources": [],
                "reliability": "not_applicable",
                "cached": False,
                "notice": HEALTH_DISCLAIMER,
            },
        )

    app.include_router(router)  # 挂载核心 REST / SSE 路由（/api/v1/* 与 /health）
    if STATIC_DIR.exists():  # 前后端一体托管内置静态页面与图标资源
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        if STATIC_FAVICON.exists():
            return FileResponse(STATIC_FAVICON, media_type="image/png")
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        if STATIC_INDEX.exists():
            return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<h1>星邻大健康 AI 智能助手</h1><p>请访问 <a href='/docs'>/docs</a> 调试接口。</p>"
        )

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run()
