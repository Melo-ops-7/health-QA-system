"""接口接入层：FastAPI 路由（/api/v1/qa, /api/v1/sessions/{id}, /health）。"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage

from core.logging import logger
from schemas.qa import (
    HEALTH_DISCLAIMER,
    ComponentHealth,
    HealthResponse,
    QARequest,
    QAResponse,
)

router = APIRouter()


@router.post("/api/v1/qa", response_model=QAResponse, summary="大健康自然语言问答（支持可选短期记忆与真多跳）")
async def ask_health_question(req: QARequest, request: Request) -> QAResponse:
    question = req.question.strip()
    session_id = req.session_id.strip() if req.session_id and req.session_id.strip() else None

    if not question:
        return QAResponse(
            status="error",
            answer="请输入有效的中文大健康咨询问题。",
            route="validation",
            reliability="not_applicable",
            notice=HEALTH_DISCLAIMER,
            session_id=session_id,
        )

    cache = request.app.state.cache
    agent = request.app.state.agent

    if session_id and req.history:
        await asyncio.to_thread(  # 服务重启内存丢失时，用前端历史自动回填短期记忆
            agent.hydrate_session_memory_if_empty,
            session_id,
            [h.model_dump() for h in req.history],
        )

    effective_q, rewritten_q = await asyncio.to_thread(  # 指代消解：将“怎么治”等追问改写为完整检索句
        agent.resolve_question_with_context, question, session_id
    )

    async def _compute() -> QAResponse:
        return await asyncio.to_thread(  # 同步推理卸载到线程池，避免阻塞 FastAPI 异步事件循环
            agent.ask,
            question,
            session_id,
            effective_q,
            rewritten_q,
        )

    try:
        # 若当前会话已有上下文，且问题未含明确实体也未被规则改写（例如“明天还能打球吗”），
        # 跳过共享 Redis 缓存，交由带历史的智能路由独立判断，防止跨会话缓存串题
        bypass_shared_cache = False
        if session_id and not rewritten_q:
            has_history = bool(await asyncio.to_thread(agent.get_session_messages, session_id))
            if has_history and not agent.kg.extractor.extract(effective_q):
                bypass_shared_cache = True

        if bypass_shared_cache:
            resp = await _compute()
        else:
            # 按 session_id 隔离 Redis 缓存，确保开启新对话时不会命中其他对话的缓存
            resp = await cache.get_or_compute(effective_q, _compute, session_id=session_id)  # 会话级缓存 + Singleflight 并发合并
            if session_id and resp.cached:
                mem_count = await asyncio.to_thread(  # 命中缓存也同步写入短期记忆，防后续追问断层
                    agent.record_cached_turn, session_id, question, resp.answer
                )
                resp = resp.model_copy(
                    update={
                        "session_id": session_id,
                        "rewritten_question": rewritten_q,
                        "memory_messages": mem_count,
                    }
                )
        return resp
    except Exception as exc:
        logger.exception("问答接口处理未预期异常: %s", type(exc).__name__)
        return QAResponse(
            status="error",
            answer="当前问答服务暂时繁忙，请稍后重试。",
            route="error",
            sources=[],
            reliability="not_applicable",
            cached=False,
            notice="服务异常提示：系统已自动隔离内部错误，正常服务不受影响。",
            session_id=session_id,
        )


def _sse_frame(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/api/v1/qa/stream", summary="大健康流式问答（SSE：实时进度 + 逐字输出 + 核验落盘）")
async def ask_health_question_stream(req: QARequest, request: Request) -> StreamingResponse:
    question = req.question.strip()
    session_id = req.session_id.strip() if req.session_id and req.session_id.strip() else None

    async def event_generator():
        if not question:
            empty_resp = QAResponse(
                status="error",
                answer="请输入有效的中文大健康咨询问题。",
                route="validation",
                reliability="not_applicable",
                notice=HEALTH_DISCLAIMER,
                session_id=session_id,
            )
            yield _sse_frame("done", empty_resp.model_dump())
            return

        cache = request.app.state.cache
        agent = request.app.state.agent

        if session_id and req.history:
            await asyncio.to_thread(
                agent.hydrate_session_memory_if_empty,
                session_id,
                [h.model_dump() for h in req.history],
            )

        effective_q, rewritten_q = await asyncio.to_thread(
            agent.resolve_question_with_context, question, session_id
        )

        bypass_shared_cache = False
        if session_id and not rewritten_q:
            has_history = bool(await asyncio.to_thread(agent.get_session_messages, session_id))
            if has_history and not agent.kg.extractor.extract(effective_q):
                bypass_shared_cache = True

        # 1. 仅命中当前会话自身的有效缓存（不同 session_id 彻底隔离，新对话绝不复用旧对话缓存）
        if not bypass_shared_cache and hasattr(cache, "get_cached_question"):
            cached_resp = await asyncio.to_thread(
                cache.get_cached_question, effective_q, session_id
            )
            if cached_resp is not None:
                if session_id:
                    mem_count = await asyncio.to_thread(
                        agent.record_cached_turn, session_id, question, cached_resp.answer
                    )
                    cached_resp = cached_resp.model_copy(
                        update={
                            "session_id": session_id,
                            "rewritten_question": rewritten_q,
                            "memory_messages": mem_count,
                        }
                    )
                yield _sse_frame("done", cached_resp.model_dump())
                return

        # 2. 流式执行：通过 asyncio.Queue 实时推送 status / delta / reset / done 事件
        yield _sse_frame("status", {"stage": "routing", "message": "正在理解您的问题并匹配最佳查询方式..."})

        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _on_event(evt: Dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, evt)  # 跨线程安全投递流式事件（status/delta/reset）到 SSE 队列

        async def _runner() -> None:
            try:
                resp = await asyncio.to_thread(
                    agent.ask_with_events,
                    question,
                    session_id,
                    effective_q,
                    rewritten_q,
                    _on_event,
                )
                if not bypass_shared_cache and hasattr(cache, "set_cached_question"):
                    await asyncio.to_thread(
                        cache.set_cached_question, effective_q, resp, session_id
                    )
                queue.put_nowait({"type": "done", "payload": resp.model_dump()})
            except Exception as exc:
                logger.exception("流式问答接口处理未预期异常: %s", type(exc).__name__)
                err_resp = QAResponse(
                    status="error",
                    answer="当前问答服务暂时繁忙，请稍后重试。",
                    route="error",
                    sources=[],
                    reliability="not_applicable",
                    cached=False,
                    notice="服务异常提示：系统已自动隔离内部错误，正常服务不受影响。",
                    session_id=session_id,
                )
                queue.put_nowait({"type": "done", "payload": err_resp.model_dump()})
            finally:
                queue.put_nowait(None)

        runner_task = asyncio.create_task(_runner())
        try:
            while True:
                evt = await queue.get()
                if evt is None:
                    break
                etype = str(evt.get("type") or "status")
                if etype == "done":
                    yield _sse_frame("done", evt["payload"])
                else:
                    yield _sse_frame(etype, evt)
        finally:
            if not runner_task.done():
                runner_task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 关闭反向代理缓冲，保证 SSE 逐字实时推送
        },
    )


@router.get("/api/v1/sessions/{session_id}", summary="查看会话当前裁剪后的短期记忆窗口")
async def get_session_memory(session_id: str, request: Request):
    agent = request.app.state.agent
    msgs = await asyncio.to_thread(agent.get_session_messages, session_id)
    return {
        "session_id": session_id,
        "max_messages": request.app.state.settings.memory_window_messages,
        "message_count": len(msgs),
        "messages": [
            {
                "role": "human" if isinstance(m, HumanMessage) else "ai",
                "content": str(getattr(m, "content", "") or "")[:200],
            }
            for m in msgs
        ],
    }


@router.delete("/api/v1/sessions/{session_id}", summary="清空指定会话的短期记忆与会话缓存")
async def clear_session_memory(session_id: str, request: Request):
    agent = request.app.state.agent
    cache = request.app.state.cache
    removed = await asyncio.to_thread(agent.clear_session_memory, session_id)
    cleared_cache = 0
    if hasattr(cache, "clear_session_cache"):
        cleared_cache = await asyncio.to_thread(cache.clear_session_cache, session_id)  # 联动清理该会话的 Redis 缓存
    return {
        "session_id": session_id,
        "removed_messages": removed,
        "cleared_cache_keys": cleared_cache,
    }


@router.get("/health", response_model=HealthResponse, summary="服务健康检查")
async def health_check(request: Request) -> HealthResponse:
    neo4j_ok, neo4j_detail = await asyncio.to_thread(request.app.state.neo4j.health_check)
    milvus_ok, milvus_detail = await asyncio.to_thread(request.app.state.rag.health_check)
    redis_ok, redis_detail = await asyncio.to_thread(request.app.state.cache.health_check)
    llm_ok = request.app.state.llm.is_available

    components: Dict[str, ComponentHealth] = {
        "neo4j": ComponentHealth(status="up" if neo4j_ok else "down", detail=neo4j_detail),
        "milvus": ComponentHealth(status="up" if milvus_ok else "down", detail=milvus_detail),
        "redis": ComponentHealth(status="up" if redis_ok else "down", detail=redis_detail),
        "llm": ComponentHealth(
            status="up" if llm_ok else "unconfigured",
            detail="configured" if llm_ok else "api_key_missing",
        ),
    }

    if neo4j_ok and milvus_ok and redis_ok:
        overall = "healthy"
    elif neo4j_ok or milvus_ok:  # 图谱与向量库至少一项可用即降级对外服务
        overall = "degraded"
    else:
        overall = "unhealthy"

    return HealthResponse(status=overall, components=components)
