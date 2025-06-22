"""Milvus 基础设施适配器：实现 VectorStorePort（原生支持本地 Milvus Lite 与远程 Standalone，稠密+稀疏+RRF+余弦门槛+断点续传）。"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from pymilvus import AnnSearchRequest, DataType, MilvusClient, RRFRanker

from contexts.health_qa.domain.ports import RetrievedChunk
from contexts.health_qa.infrastructure.embedder import BGEM3Embedder
from core.config import PROJECT_ROOT, Settings, get_settings
from core.logging import logger

DENSE_DIM = 1024  # 与本地 BGE-M3 稠密向量维度一致
# Windows 下运行 Milvus Lite 需调大 gRPC keepalive，避免长空闲或批处理触发 GOAWAY / too_many_pings
LITE_GRPC_OPTIONS: Dict[str, Any] = {"grpc.keepalive_time_ms": 2**31 - 1}


def _is_local_lite_uri(uri: str) -> bool:
    u = (uri or "").strip().lower()
    return bool(u) and not u.startswith(("http://", "https://", "tcp://", "unix://"))  # 非网络协议 URI 视为本地 Milvus Lite 文件路径


def _resolve_milvus_uri(uri: str) -> str:
    raw = (uri or "").strip()
    if not _is_local_lite_uri(raw):
        return raw
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")  # 按 UTF-8 字节截断，防超 Milvus VARCHAR 字节上限


class MilvusVectorAdapter:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedder: Optional[BGEM3Embedder] = None,
    ):
        self.settings = settings or get_settings()
        self.embedder = embedder or BGEM3Embedder(self.settings)
        self.collection_name = self.settings.milvus_collection
        self._client: Optional[MilvusClient] = None
        self._loaded: bool = False

    def _get_client(self) -> MilvusClient:
        if self._client is None:
            target_uri = self.settings.effective_milvus_uri
            resolved_uri = _resolve_milvus_uri(target_uri)
            if _is_local_lite_uri(target_uri):
                self._client = MilvusClient(
                    uri=resolved_uri,
                    timeout=15.0,
                    grpc_options=LITE_GRPC_OPTIONS,
                )
            else:
                self._client = MilvusClient(uri=resolved_uri, timeout=5.0)
            self._loaded = False
        return self._client

    def _ensure_loaded(self, client: MilvusClient) -> None:
        """Milvus Lite 重启后集合默认为 released 状态，检索前需显式 load_collection。"""
        if self._loaded:
            return
        try:
            client.load_collection(self.collection_name)
            self._loaded = True
        except Exception as exc:
            logger.warning("Milvus 加载集合失败: %s", type(exc).__name__)
            raise

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
            self._loaded = False

    def health_check(self) -> Tuple[bool, str]:
        try:
            client = self._get_client()
            mode = "lite" if _is_local_lite_uri(self.settings.effective_milvus_uri) else "standalone"
            has_col = client.has_collection(self.collection_name)
            if has_col:
                self._ensure_loaded(client)
                stats = client.get_collection_stats(self.collection_name)
                return True, f"mode={mode}, collection={self.collection_name}, rows={stats.get('row_count', 0)}"
            return True, f"mode={mode}, connected(collection_not_created)"
        except Exception as exc:
            logger.warning("Milvus 健康检查失败: %s", type(exc).__name__)
            self._client = None
            self._loaded = False
            return False, "connection_failed"

    def ensure_collection(self) -> None:
        client = self._get_client()
        if client.has_collection(self.collection_name):
            return

        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("doc_name", DataType.VARCHAR, max_length=256)
        schema.add_field("source", DataType.VARCHAR, max_length=256)
        schema.add_field("location", DataType.VARCHAR, max_length=256)
        schema.add_field("text", DataType.VARCHAR, max_length=4096)
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)

        index_params = client.prepare_index_params()
        index_params.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")  # 稠密向量余弦相似度：捕捉语义相近
        index_params.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")  # 稀疏向量内积：精准命中医学专有名词

        client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
        )
        logger.info("已创建 Milvus 混合检索集合: %s", self.collection_name)

    def upsert_documents(
        self,
        docs: List[Dict[str, str]],
        batch_size: int = 32,
        skip_existing: bool = True,
        max_length: int = 384,
    ) -> int:
        if not docs:
            return 0
        self.ensure_collection()
        client = self._get_client()
        total_docs = len(docs)
        written = 0
        skipped = 0
        t_start = time.time()

        for start in range(0, total_docs, batch_size):
            batch = docs[start : start + batch_size]
            batch_with_ids: List[Tuple[str, Dict[str, str]]] = []
            for d in batch:
                key = f"{d['doc_name']}|{d['source']}|{d['location']}"
                doc_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]  # 确定性主键：支持幂等 upsert 与断点续传
                batch_with_ids.append((doc_id, d))

            if skip_existing:
                try:
                    existing_rows = client.get(
                        collection_name=self.collection_name,
                        ids=[doc_id for doc_id, _ in batch_with_ids],
                        output_fields=["id"],
                    )
                    existing_ids = {r["id"] for r in existing_rows}
                    if existing_ids:
                        skipped += len(existing_ids)
                        batch_with_ids = [
                            (doc_id, d) for doc_id, d in batch_with_ids if doc_id not in existing_ids
                        ]
                except Exception:
                    pass

            if not batch_with_ids:
                continue

            texts = [_truncate_utf8(d["text"], 3900) for _, d in batch_with_ids]
            dense_vecs, sparse_vecs = self.embedder.encode(
                texts, batch_size=min(16, len(texts)), max_length=max_length
            )
            rows: List[Dict[str, Any]] = []
            for (doc_id, d), txt, dv, sv in zip(batch_with_ids, texts, dense_vecs, sparse_vecs):
                rows.append(
                    {
                        "id": doc_id,
                        "doc_name": _truncate_utf8(d["doc_name"], 240),
                        "source": _truncate_utf8(d["source"], 240),
                        "location": _truncate_utf8(d["location"], 240),
                        "text": txt,
                        "dense_vector": dv,
                        "sparse_vector": sv,
                    }
                )
            client.upsert(collection_name=self.collection_name, data=rows)
            written += len(rows)
            done = start + len(batch)
            elapsed = max(1e-3, time.time() - t_start)
            rate = written / elapsed
            remain = max(0, total_docs - done)
            eta_min = (remain / rate / 60.0) if rate > 0 else 0.0
            logger.info(
                "Milvus 进度: %d / %d (本次写入 %d, 跳过已有 %d, 速度 %.2f 条/秒, 预计剩余 %.1f 分钟)",
                done, total_docs, written, skipped, rate, eta_min,
            )
        return written

    def hybrid_search(
        self, query: str, top_k: int = 5, min_dense_score: float = 0.48
    ) -> List[RetrievedChunk]:
        client = self._get_client()
        if not client.has_collection(self.collection_name):
            return []
        self._ensure_loaded(client)  # Lite 重启后集合默认 released，检索前先 load

        dense_vecs, sparse_vecs = self.embedder.encode([query])

        top1_dense = client.search(
            collection_name=self.collection_name,
            data=dense_vecs,
            anns_field="dense_vector",
            search_params={"metric_type": "COSINE"},
            limit=1,
            output_fields=["doc_name"],
        )
        if not top1_dense or not top1_dense[0]:
            return []
        best_cosine = float(top1_dense[0][0].get("distance", 0.0))
        if best_cosine < min_dense_score:  # 相关性门槛过滤：Top1 语义分过低直接拒召，防凑无关文献
            logger.info("RAG 相关性过低 (best_cosine=%.3f < %.2f)，跳过召回", best_cosine, min_dense_score)
            return []

        dense_req = AnnSearchRequest(
            data=dense_vecs,
            anns_field="dense_vector",
            param={"metric_type": "COSINE"},
            limit=top_k * 2,
        )
        sparse_req = AnnSearchRequest(
            data=sparse_vecs,
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=top_k * 2,
        )

        results = client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=RRFRanker(k=60),  # 倒数排名融合（RRF），无量纲合并稠密+稀疏两路召回
            limit=top_k,
            output_fields=["doc_name", "source", "location", "text"],
        )

        chunks: List[RetrievedChunk] = []
        if not results:
            return chunks
        for hit in results[0]:
            ent = hit.get("entity", {})
            raw_doc_name = str(ent.get("doc_name", "") or "")
            src = str(ent.get("source", "") or "")
            loc = str(ent.get("location", "") or "")
            # 兼容存量 Milvus 数据：去掉早期入库拼接的“健康百科”后缀，还原 medical.json 原始条目名
            if (
                ("medical.json" in src or loc.startswith("疾病条目:"))
                and raw_doc_name.endswith("健康百科")
                and len(raw_doc_name) > 4
            ):
                raw_doc_name = raw_doc_name[:-4]
            chunks.append(
                RetrievedChunk(
                    doc_name=raw_doc_name,
                    source=src,
                    location=loc,
                    text=ent.get("text", ""),
                    score=float(hit.get("distance", hit.get("score", 0.0))),
                )
            )
        return chunks
