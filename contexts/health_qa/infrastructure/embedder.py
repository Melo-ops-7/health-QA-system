"""本地 BGE-M3 向量编码器（懒加载单例）：输出 1024 维稠密向量与稀疏词权向量。"""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

from core.config import Settings, get_settings
from core.logging import logger


class BGEM3Embedder:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._model = None
        self._lock = threading.Lock()  # 双重检查锁，保证多线程下仅懒加载一次模型

    def _ensure_loaded(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from FlagEmbedding import BGEM3FlagModel

                    logger.info(
                        "正在加载本地 BGE-M3 模型: %s (device=%s)",
                        self.settings.bge_m3_model_path,
                        self.settings.bge_m3_device,
                    )
                    self._model = BGEM3FlagModel(
                        self.settings.bge_m3_model_path,
                        use_fp16=False,  # CPU 环境禁用 FP16，防精度或算子不兼容报错
                        device=self.settings.bge_m3_device,
                    )
        return self._model

    def encode(
        self, texts: List[str], batch_size: int = 16, max_length: int = 512
    ) -> Tuple[List[List[float]], List[Dict[int, float]]]:
        if not texts:
            return [], []
        model = self._ensure_loaded()
        out = model.encode(
            texts,
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,  # 1024 维稠密语义向量
            return_sparse=True,  # 词权稀疏向量，支撑 Milvus 混合检索
            return_colbert_vecs=False,
        )
        dense_vecs: List[List[float]] = [vec.tolist() for vec in out["dense_vecs"]]
        sparse_vecs: List[Dict[int, float]] = []
        for lex in out["lexical_weights"]:
            sp = {int(k): float(v) for k, v in lex.items() if float(v) > 0.0}
            if not sp:
                sp = {0: 1e-6}  # 防空稀疏向量导致 Milvus 报错，填极小占位权重
            sparse_vecs.append(sp)
        return dense_vecs, sparse_vecs
