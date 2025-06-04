"""全局配置管理：统一从 .env / 环境变量加载，避免敏感凭证硬编码或泄露。"""

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Neo4j
    neo4j_uri: str = "neo4j://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "djk"

    # Milvus（默认本地 Milvus Lite，无需 Docker；留空 MILVUS_URI 避免与 pymilvus 内置环境变量冲突）
    # 如需切回独立部署的 Milvus Standalone，可在 .env 中设置 MILVUS_URI=http://127.0.0.1:19530
    milvus_lite_path: str = "data/milvus_lite.db"  # 本地嵌入式 Milvus Lite 存储目录（免 Docker）
    milvus_uri: str = ""  # 远程 Standalone 地址；留空防止 pymilvus 启动时解析本地路径报错
    milvus_collection: str = "xinglin_health_docs"  # 向量集合名（百科 + 医学 PDF 切片）

    # BGE-M3
    bge_m3_model_path: str = r"C:\Users\Windows\.cache\models\bge-m3"  # 本地离线向量模型路径
    bge_m3_device: str = "cpu"  # 无独立显卡时走 CPU 推理

    # Redis
    redis_url: str = "redis://127.0.0.1:6379/0"
    cache_ttl_seconds: int = 1800  # 单条问答缓存过期时间（秒）
    redis_timeout_seconds: float = 0.5  # 超时快速穿透，防止 Redis 抖动拖慢问答

    # LLM (OpenAI-compatible)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_fast_model: str = ""  # 可选轻量模型，用于路由/核验/相关性筛选提速
    llm_timeout_seconds: float = 30.0

    # App & Limits
    medical_data_path: str = str(PROJECT_ROOT / "data" / "medical.json")
    max_agent_hops: int = Field(default=3, ge=1, le=5)  # ReAct 多跳工具调用最大跳数上限（支持 3 轮并行多工具推理）
    max_answer_chars: int = Field(default=2500, ge=200, le=8000)  # 单次回答字符截断上限
    memory_window_messages: int = Field(default=10, ge=2, le=40)  # 短期记忆滑动窗口（10 条 = 5 轮对话）

    @property
    def effective_milvus_uri(self) -> str:  # 远程 MILVUS_URI 优先，未配置时回落本地 Milvus Lite
        return self.milvus_uri.strip() or self.milvus_lite_path.strip() or "data/milvus_lite.db"

    @property
    def effective_fast_model(self) -> str:
        return self.llm_fast_model.strip() or self.llm_model

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key and self.llm_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
