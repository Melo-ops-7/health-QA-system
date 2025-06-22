"""Redis 缓存 + Singleflight 并发请求合并基础设施适配器：实现 CachePort。"""

from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Awaitable, Callable, Dict, Optional, Tuple

import redis

from core.config import Settings, get_settings
from core.logging import logger
from schemas.qa import QAResponse

_PUNCT_RE = re.compile(r"[\s？?！!。.,，、；;：:~～]+")


def normalize_question(question: str) -> str:
    cleaned = _PUNCT_RE.sub("", question.strip().lower())  # 去空白与标点归一化，提升同义问法命中率
    return cleaned or question.strip().lower()


def build_cache_key(question: str, session_id: Optional[str] = None) -> str:
    norm = normalize_question(question)
    sid = (session_id or "").strip()
    if sid:
        digest = hashlib.sha256(f"{sid}::{norm}".encode("utf-8")).hexdigest()[:24]
        return f"djk:qa:v2:sess:{sid}:{digest}"  # 绑定 session_id 隔离缓存，新对话绝不命中旧会话缓存
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]
    return f"djk:qa:v2:{digest}"


class RedisCacheAdapter:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._client: Optional[redis.Redis] = None
        self._inflight: Dict[str, asyncio.Future] = {}  # Singleflight 在途表：合并同 key 并发重复请求
        self._connect()

    def _connect(self) -> None:
        try:
            self._client = redis.Redis.from_url(
                self.settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=self.settings.redis_timeout_seconds,
                socket_timeout=self.settings.redis_timeout_seconds,
            )
        except Exception as exc:
            logger.warning("Redis 客户端初始化失败（将自动跳过缓存）: %s", type(exc).__name__)
            self._client = None

    def health_check(self) -> Tuple[bool, str]:
        if self._client is None:
            return False, "client_not_initialized"
        try:
            if self._client.ping():
                return True, "pong"
            return False, "ping_false"
        except Exception as exc:
            logger.warning("Redis 健康检查失败: %s", type(exc).__name__)
            return False, "connection_failed"

    def get_cached(self, key: str) -> Optional[QAResponse]:
        if self._client is None:
            return None
        try:
            raw = self._client.get(key)
            if not raw:
                return None
            resp = QAResponse.model_validate_json(raw)
            resp.cached = True
            return resp
        except Exception as exc:
            logger.warning("Redis 读取失败，自动穿透执行问答: %s", type(exc).__name__)
            return None

    def set_cached(self, key: str, resp: QAResponse) -> None:
        # 仅缓存查询了本地知识库的成功回答；direct_simple 或无本地来源的通用常识兜底不入缓存
        if (
            self._client is None
            or resp.status != "success"
            or resp.route == "direct_simple"
            or (not resp.sources and resp.reliability == "low_confidence")
        ):
            return
        try:
            to_store = resp.model_copy(update={"cached": False})  # 写入前重置 cached，由读取侧统一标记 True
            self._client.setex(
                key,
                self.settings.cache_ttl_seconds,
                to_store.model_dump_json(),
            )
        except Exception as exc:
            logger.warning("Redis 写入失败（忽略不影响主流程）: %s", type(exc).__name__)

    def get_cached_question(
        self, question: str, session_id: Optional[str] = None
    ) -> Optional[QAResponse]:
        return self.get_cached(build_cache_key(question, session_id=session_id))

    def set_cached_question(
        self, question: str, resp: QAResponse, session_id: Optional[str] = None
    ) -> None:
        self.set_cached(build_cache_key(question, session_id=session_id), resp)

    def clear_session_cache(self, session_id: str) -> int:
        sid = (session_id or "").strip()
        if self._client is None or not sid:
            return 0
        try:
            keys = list(self._client.scan_iter(match=f"djk:qa:v2:sess:{sid}:*"))  # 用 SCAN 分批扫描清理，避免 KEYS 阻塞 Redis
            if keys:
                return int(self._client.delete(*keys))
            return 0
        except Exception as exc:
            logger.warning("清理会话 Redis 缓存失败: %s", type(exc).__name__)
            return 0

    async def get_or_compute(
        self,
        question: str,
        compute_fn: Callable[[], Awaitable[QAResponse]],
        session_id: Optional[str] = None,
    ) -> QAResponse:
        key = build_cache_key(question, session_id=session_id)
        cached = self.get_cached(key)
        if cached is not None:
            return cached

        existing_future = self._inflight.get(key)
        if existing_future is not None:
            logger.info("命中并发重复请求合并（Singleflight），等待首个请求结果")
            shared: QAResponse = await asyncio.shield(existing_future)  # shield 防单个调用取消波及其他等待者
            return shared.model_copy(update={"cached": True})

        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._inflight[key] = future
        try:
            result = await compute_fn()
            self.set_cached(key, result)
            if not future.done():
                future.set_result(result)
            return result
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)
            raise
        finally:
            self._inflight.pop(key, None)  # 无论成败均释放占位，防后续请求死等
