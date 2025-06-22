"""Neo4j 基础设施适配器：实现 GraphStorePort，强制只读事务 + Cypher 安全校验。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from neo4j import GraphDatabase

from contexts.health_qa.domain.ports import ENTITY_LABELS
from contexts.health_qa.domain.validators import validate_readonly_cypher
from core.config import Settings, get_settings
from core.logging import logger


class Neo4jGraphAdapter:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._driver = None
        try:
            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
                connection_timeout=5.0,  # 快速失败超时，防图库离线拖垮启动
            )
        except Exception as exc:
            logger.warning("Neo4j Driver 初始化失败: %s", type(exc).__name__)
            self._driver = None

    def close(self) -> None:
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass

    def health_check(self) -> Tuple[bool, str]:
        if self._driver is None:
            return False, "driver_not_initialized"
        try:
            with self._driver.session(database=self.settings.neo4j_database) as session:
                res = session.execute_read(lambda tx: tx.run("RETURN 1 AS ok").single())
                if res and res["ok"] == 1:
                    return True, f"database={self.settings.neo4j_database}"
            return False, "unexpected_response"
        except Exception as exc:
            logger.warning("Neo4j 健康检查失败: %s", type(exc).__name__)
            return False, "connection_failed"

    def ensure_name_indexes(self) -> None:
        if self._driver is None:
            return
        with self._driver.session(database=self.settings.neo4j_database) as session:
            for label in ENTITY_LABELS:
                idx_name = f"idx_{label.lower()}_name"
                session.run(
                    f"CREATE INDEX {idx_name} IF NOT EXISTS FOR (n:{label}) ON (n.name)"  # 为 7 类实体 name 建索引加速匹配
                )
        logger.info("已确认 Neo4j 7 类实体 name 索引")

    def execute_readonly(
        self, cypher: str, params: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        validate_readonly_cypher(cypher)  # 语法层拦截任何写操作 Cypher
        if self._driver is None:
            raise RuntimeError("Neo4j 不可用")
        params = params or {}
        with self._driver.session(database=self.settings.neo4j_database) as session:
            return session.execute_read(  # 协议层强制只读事务，双重防写
                lambda tx: [record.data() for record in tx.run(cypher, params)]
            )

    def explain_readonly(
        self, cypher: str, params: Optional[Dict[str, Any]] = None
    ) -> None:
        validate_readonly_cypher(cypher)  # EXPLAIN 预校验前同样执行只读校验
        if self._driver is None:
            raise RuntimeError("Neo4j 不可用")
        params = params or {}
        with self._driver.session(database=self.settings.neo4j_database) as session:
            session.execute_read(  # 仅生成执行计划不扫描全库，提前捕获语法与模式错误
                lambda tx: tx.run(f"EXPLAIN {cypher}", params).consume()
            )

    def load_entity_vocab(self) -> Dict[str, Set[str]]:
        vocab: Dict[str, Set[str]] = {label: set() for label in ENTITY_LABELS}
        for label in ENTITY_LABELS:
            rows = self.execute_readonly(
                f"MATCH (n:{label}) WHERE n.name IS NOT NULL RETURN n.name AS name"
            )
            for row in rows:
                name = str(row["name"]).strip()
                if len(name) >= 2:
                    vocab[label].add(name)
        return vocab
