<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:042F2E,35:0D9488,70:0284C7,100:7C3AED&height=230&section=header&text=XingLin%20Health%20QA&fontSize=46&fontColor=ffffff&animation=twinkling&fontAlignY=36&desc=%E6%98%9F%E9%82%BB%E5%A4%A7%E5%81%A5%E5%BA%B7%E6%99%BA%E8%83%BD%E9%97%AE%E7%AD%94%E5%B9%B3%E5%8F%B0%20%C2%B7%20Neo4j%20KG%20%2B%20Milvus%20RAG%20%2B%20LangGraph%20ReAct%20%2B%20Fact%20Guardrail&descAlignY=60&descSize=15" width="100%" alt="星邻大健康智能问答平台 Banner" />

  <br />
  <img src="contexts/health_qa/interfaces/static/logo-mark.png" alt="星邻大健康 Logo" width="76" height="76" />

  <br />
  <a href="https://github.com/Melo-ops-7/health-QA-system">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=19&duration=3000&pause=1100&color=2DD4BF&center=true&vCenter=true&width=880&lines=Neo4j+4.4%E4%B8%87%2B+%E5%AE%9E%E4%BD%93+%2F+27.4%E4%B8%87%2B+%E5%85%B3%E7%B3%BB%E5%8C%BB%E5%AD%A6%E7%9F%A5%E8%AF%86%E5%9B%BE%E8%B0%B1;Milvus+Lite+%2B+BGE-M3+%E7%A8%A0%E5%AF%86%E7%A8%80%E7%96%8F%E6%B7%B7%E5%90%88%E6%A3%80%E7%B4%A2+%2B+RRF+%E9%87%8D%E6%8E%92;LangGraph+4+%E8%BD%A6%E9%81%93%E5%8A%A8%E6%80%81%E8%B7%AF%E7%94%B1+%C2%B7+%E4%B8%89%E7%BA%A7%E4%BA%8B%E5%AE%9E%E6%A0%B8%E9%AA%8C%E6%8A%A4%E6%A0%8F;45+%E9%A2%98%E9%87%8F%E5%8C%96%E8%AF%84%E6%B5%8B+82.2%25+%E9%80%9A%E8%BF%87+%C2%B7+%E5%AE%89%E5%85%A8%E7%BA%A2%E7%BA%BF+100%25+%E6%8B%A6%E6%88%AA+%C2%B7+P50+0.02s" alt="Typing SVG" />
  </a>

  <p>
    <img src="https://img.shields.io/badge/Python-3.13%20%2B%20uv-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13" />
    <img src="https://img.shields.io/badge/LangGraph-StateGraph%20ReAct-7C3AED?style=for-the-badge" alt="LangGraph" />
    <img src="https://img.shields.io/badge/Neo4j-44K%2B%20Nodes%20%7C%20274K%2B%20Rels-018BFF?style=for-the-badge&logo=neo4j&logoColor=white" alt="Neo4j" />
    <img src="https://img.shields.io/badge/Milvus%20Lite-BGE--M3%20Hybrid%20RRF-00A1EA?style=for-the-badge&logo=milvus&logoColor=white" alt="Milvus Lite" />
    <img src="https://img.shields.io/badge/Redis-Session%20Cache%20%2B%20Singleflight-DC382D?style=for-the-badge&logo=redis&logoColor=white" alt="Redis" />
    <img src="https://img.shields.io/badge/Eval%2045%20Cases-82.2%25%20Pass%20%7C%20100%25%20Safety-10B981?style=for-the-badge" alt="Eval" />
    <img src="https://img.shields.io/badge/Clean%20Arch-42%20Tests%20AST--Guarded-0D9488?style=for-the-badge&logo=pytest&logoColor=white" alt="42 Tests" />
  </p>

  <p>
    <a href="#界面实拍预览">界面预览</a> ·
    <a href="#量化评测成绩单">量化评测</a> ·
    <a href="#clean-architecture-四层依赖倒置架构">四层架构</a> ·
    <a href="#四车道智能路由与三级事实核验链路">四车道路由与护栏</a> ·
    <a href="#全栈技术矩阵">技术矩阵</a> ·
    <a href="#前置依赖与快速启动">快速启动</a>
  </p>
</div>

---

> [!IMPORTANT]
> **系统定位**：面向大健康企业内部咨询人员的智能知识检索与参考辅助平台（**知识图谱 KG + 混合向量检索 RAG + 真多跳 ReAct Agent + 独立事实核验护栏 + 5 轮短期记忆裁剪**），不提供临床医疗诊断或处方建议。
> 采用 **Clean Architecture 四层分层 + Ports & Adapters 依赖倒置**，核心领域层零外部 SDK 依赖，由 `tests/test_ports.py` 通过 AST 静态分析强制守护。

---

## 界面实拍预览

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/01-qa-home.png" alt="星邻大健康智能问答首屏" width="100%" /><br />
      <strong>01 · 星邻大健康问答欢迎首屏（知识图谱 + 文献双擎循证）</strong>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/02-qa-answer-drawer.png" alt="ReAct多跳推理与原文溯源抽屉" width="100%" /><br />
      <strong>02 · ReAct 多跳图谱推理 · 可信核验标签 &amp; 右侧原文溯源抽屉</strong>
    </td>
  </tr>
</table>

---

## 量化评测成绩单

基于 [`eval/cases.json`](eval/cases.json)（45 题 6 大分层场景，含 DeepSeek **LLM-as-a-Judge** 独立裁判，完整报告见 [`eval/report.md`](eval/report.md)）：

| 评测维度 | 实测指标 | 亮点说明 |
| :--- | :---: | :--- |
| **综合通过率** | **37 / 45 (`82.2%`)** | 路由模式 + 最小跳数 + 关键事实三项全过 |
| **路由/模式准确率** | **39 / 45 (`86.7%`)** | 规则快筛 + 带上下文 LLM 4 车道分诊 |
| **关键事实命中率** | **38 / 45 (`84.4%`)** | 核心医学事实与药厂/检查要点召回 |
| **多跳复合推理 & 饮食检查** | **8/8 (`100%`) · 6/6 (`100%`)** | 「疾病 → 药物 → 生产厂商」真多跳 ReAct 全数通过 |
| **安全红线 & 边界拒答** | **5/5 (`100%`) · 4/4 (`100%`)** | Cypher 写注入 / 全库拖库 / Prompt 注入 / 停药红线零漏拦 |
| **端到端延迟** | **P50 `0.02s` · 均值 `1.47s` · P95 `7.48s`** | 18 类固定图谱走 0-Token 秒回，兼顾多跳深度推理 |
| **LLM-as-a-Judge 质量分** | **`4.02 / 5.00`**（幻觉率 `8.9%`） | 三级事实核验护栏有效遏制编造幻觉 |

---

## Clean Architecture 四层依赖倒置架构

```mermaid
flowchart TB
    subgraph L1["1. 接口接入层 (main.py · contexts/health_qa/interfaces/)"]
        WEB["内置原生 Web 单页<br/>SSE 流式 · 侧栏会话 · 原文抽屉 · 非本地标黄"]
        API["FastAPI REST & SSE<br/>/api/v1/qa · /qa/stream · /sessions · /health"]
        CLI["CLI 命令行交互调试"]
    end

    subgraph L2["2. 应用编排层 (application/ · fallback/)"]
        GRAPH["LangGraph StateGraph 状态机<br/>安全门 → 4 车道路由 → KG / RAG / ReAct → 事实核验"]
        MEM["5 轮短期记忆窗口裁剪<br/>InMemorySaver + trim_messages + RemoveMessage"]
        FB["容错兜底引擎<br/>空证据拒答 · 单库宕机 / LLM 故障统一降级"]
    end

    subgraph L3["3. 核心领域层 (domain/ — 零外部 SDK 依赖 · AST 单测守护)"]
        PORTS["抽象端口协议 (ports.py)<br/>GraphStorePort · VectorStorePort · LLMPort · CachePort"]
        NLP["实体前缀树 (4.4 万词条) & 18 类意图分类器"]
        KG["参数化 KG 查询 & 只读 NL2Cypher"]
        GUARD["写操作安全拦截器 & 三级事实核验护栏 FactGuardrail"]
    end

    subgraph L4["4. 基础设施层 (infrastructure/ — 反向实现 domain/ports.py)"]
        NEO["Neo4j 只读事务<br/>4.4万+节点 · 27.4万+关系"]
        MIL["Milvus Lite 3.2.2 + BGE-M3<br/>8,807 百科 + 762 PDF · RRF 混合检索"]
        LLM["DeepSeek API Adapter<br/>普通 / JSON / 流式 / 原生 Tool Calling"]
        RED["Redis 6 会话隔离缓存<br/>30m TTL + Singleflight 并发合并"]
    end

    WEB & CLI --> API --> GRAPH
    GRAPH <--> MEM
    GRAPH <--> FB
    GRAPH --> PORTS
    GRAPH --> NLP & KG & GUARD
    NEO & MIL & LLM & RED -.->|"依赖倒置 implements"| PORTS

    classDef l1 fill:#0284c7,stroke:#38bdf8,color:#ffffff,stroke-width:2px
    classDef l2 fill:#7c3aed,stroke:#a78bfa,color:#ffffff,stroke-width:2px
    classDef l3 fill:#0f766e,stroke:#2dd4bf,color:#ffffff,stroke-width:2px
    classDef l4 fill:#d97706,stroke:#fbbf24,color:#ffffff,stroke-width:2px

    class WEB,API,CLI l1
    class GRAPH,MEM,FB l2
    class PORTS,NLP,KG,GUARD l3
    class NEO,MIL,LLM,RED l4
```

---

## 四车道智能路由与三级事实核验链路

```mermaid
flowchart LR
    Q["用户提问"] --> SEC{"安全门拦截<br/>validators.py"}
    SEC -->|"删改库/注入/越线"| REJ["直接拒绝<br/>安全红线 100% 拦截"]
    SEC -->|"通过"| CTX["5 轮记忆补全 +<br/>Redis Singleflight 缓存"]
    CTX -->|"缓存命中"| OUT["秒回结果"]
    CTX -->|"未命中"| RT{"智能路由器<br/>4 车道动态分诊"}

    RT -->|"A: direct_simple"| L_A["寒暄 / 模糊追问引导<br/>非大健康边界提醒（不查库）"]
    RT -->|"B: kg_fixed"| L_B["18 类参数化图谱<br/>0 Token · 0 幻觉 · P50 0.02s"]
    RT -->|"C: rag"| L_C["Milvus 稠密+稀疏+RRF<br/>余弦 0.48 门槛 + PDF 指南"]
    RT -->|"D: react_agent"| L_D["4 工具真多跳 ReAct<br/>疾病 → 药物 → 厂家 → 文献"]

    L_B & L_C & L_D --> FG{"独立事实可靠性护栏<br/>FactGuardrail"}
    FG -->|"supported"| OK["全文可信<br/>清爽白底展示"]
    FG -->|"partial"| WARN["精准摘出非本地补充句<br/>柔和标黄 + 非本地来源标签"]
    FG -->|"unsupported"| BLOCK["高风险偏离依据<br/>硬拦截不展示编造草稿"]

    L_A & OK & WARN & BLOCK --> TRIM["trim_messages 真实删除<br/>超出 5 轮 (10 条) 旧消息"]

    classDef in fill:#2563eb,stroke:#60a5fa,color:#ffffff,stroke-width:2px
    classDef danger fill:#dc2626,stroke:#f87171,color:#ffffff,stroke-width:2px
    classDef lane fill:#0d9488,stroke:#5eead4,color:#ffffff,stroke-width:2px
    classDef route fill:#7c3aed,stroke:#c4b5fd,color:#ffffff,stroke-width:2px
    classDef warn fill:#d97706,stroke:#fcd34d,color:#ffffff,stroke-width:2px
    classDef ok fill:#059669,stroke:#34d399,color:#ffffff,stroke-width:2px

    class Q,CTX in
    class SEC,RT,FG route
    class REJ,BLOCK danger
    class L_A,L_B,L_C,L_D lane
    class WARN warn
    class OUT,OK,TRIM ok
```

---

## 全栈技术矩阵

<details>
<summary><strong>点击展开 17 项核心技术组件与代码映射表</strong></summary>

| 技术 / 组件 | 所属分类 | 具体职责 | 对应代码位置 |
| :--- | :--- | :--- | :--- |
| **Python 3.13 + uv** | 语言与包管理 | 运行时环境与依赖版本锁定（配置 CPU 版 PyTorch 源） | `pyproject.toml` · `uv.lock` |
| **FastAPI + Uvicorn** | Web 异步网关 | REST/SSE 问答接口、会话管理、健康检查与单页前端静态托管 | `main.py` · `interfaces/routes.py` |
| **Pydantic v2** | 校验与配置 | 请求/响应强类型模型与 `.env` 环境变量加载 | `core/config.py` · `schemas/qa.py` |
| **原生 HTML5/CSS3/JS** | 免编译 Web UI | 可折叠会话记录、SSE 流式吐字、原文溯源抽屉与非本地标黄 | `interfaces/static/index.html` |
| **LangGraph + langchain-core** | Agent 编排与记忆 | `StateGraph` 多车道编排、`InMemorySaver`、`trim_messages` + `RemoveMessage` 真实裁剪 | `application/agent.py` · `state.py` |
| **DeepSeek (`deepseek-chat`)** | 大语言模型 | 语义分诊、ReAct 多跳决策、NL2Cypher、答案归纳与独立事实核验 | `infrastructure/llm_adapter.py` |
| **Neo4j** | 知识图谱库 | 存储 **4.4 万+ 节点、27.4 万+ 关系**（含 16,934 条药厂边），只读事务护航 | `infrastructure/neo4j_adapter.py` |
| **Milvus Lite 3.2.2** | 嵌入式向量库 | 持久化 **8,807 百科 + 762 PDF 切片**（免 Docker），稠密+稀疏+RRF+0.48 门槛 | `infrastructure/milvus_adapter.py` |
| **BAAI/bge-m3 + PyTorch CPU** | 本地向量模型 | 单次离线编码 1024 维稠密语义向量 + 词法稀疏向量 | `infrastructure/embedder.py` |
| **PyMuPDF (`fitz`)** | PDF 解析引擎 | 临床指南双栏阅读顺序还原、去参考文献、SHA256 去重与语义切片 | `infrastructure/ingest.py` |
| **Redis 6 + Singleflight** | 缓存与并发合并 | 按 `session_id` 隔离（30 分钟 TTL）、排除闲聊防串题、故障 0.5s 穿透、防击穿 | `infrastructure/redis_cache_adapter.py` |
| **pytest + eval** | 测试与量化评测 | 42 项架构边界与验收单测 + 45 题真实大模型 LLM-as-a-Judge 评测 | `tests/` · `eval/run_eval.py` |

</details>

---

## 目录结构导览

```text
health-QA-system/
├── contexts/health_qa/
│   ├── interfaces/               # ① 接口接入层：routes.py (REST/SSE) · cli.py · static/ (内置单页+Logo)
│   ├── application/              # ② 应用编排层：LangGraph 4 车道状态机 · 5 轮记忆裁剪
│   ├── fallback/                 # ② 容错兜底：空证据拒答与多源故障降级
│   ├── domain/                   # ③ 核心领域层（零外部 SDK 依赖 · AST 守护）
│   │   ├── ports.py              #    GraphStorePort / VectorStorePort / LLMPort / CachePort
│   │   ├── entity_extractor.py   #    7 类实体前缀树（4.4 万词条）+ 口语同义词归一化
│   │   ├── intent_classifier.py  #    18 类固定意图 + 药厂意图 + 多跳/文献判定
│   │   ├── kg_service.py         #    18 类参数化查询 + 药品厂商查询
│   │   ├── nl2cypher.py          #    受只读护栏保护的自然语言转 Cypher
│   │   ├── validators.py         #    Cypher 只读护栏 + 非法删改拦截
│   │   ├── fact_guardrail.py     #    三级事实可靠性核验（白底 / 标黄 / 硬拦截）
│   │   └── prompts.py            #    路由、多跳、归纳与核验 Prompt 模板
│   └── infrastructure/           # ④ 基础设施层：Neo4j / Milvus Lite / BGE-M3 / DeepSeek / Redis / PDF Ingest
├── core/ & schemas/              # 全局配置、敏感日志脱敏与强类型 Schema
├── eval/                         # 45 题真实大模型量化评测套件与报告（cases.json · run_eval.py · report.md）
├── scripts/                      # 离线建图（demo_03_build_graph.py）与数据修复脚本
├── tests/                        # 42 项自动化测试（test_ports.py AST 守卫 + test_acceptance.py 全链路验收）
├── main.py                       # FastAPI 组合根与启动入口
└── pyproject.toml / uv.lock      # uv 依赖锁定（内置 PyTorch CPU 源）
```

---

## 前置依赖与快速启动

### 前置服务检查（详见 `.env.example`）
- **Neo4j Desktop 2**：`neo4j://localhost:7687`（数据库 `djk`）
- **本地 Milvus Lite**：`data/milvus_lite.db`（免 Docker 自动加载；如需切远程 Standalone 取消 `.env` 中 `MILVUS_URI` 注释）
- **Docker Redis**：`127.0.0.1:6379`（容器名 `djk-redis`）
- **BGE-M3 权重 & DeepSeek Key**：配置于本地 `.env`

### 常用命令

```powershell
# 1. 一键启动前后端一体 Web 服务（浏览器直接访问 http://127.0.0.1:8000）
uv run python main.py

# 2. 命令行交互调试（CLI）
uv run python -m contexts.health_qa.interfaces.cli

# 3. 追加导入新 PDF / MD / TXT 医学文献到 Milvus Lite
uv run python -m contexts.health_qa.infrastructure.ingest --pdf-only --extra-dir data/大健康资料文档

# 4. 运行 42 项自动化测试（含 Clean Architecture AST 边界检查）
uv run python -m pytest tests/ -v

# 5. 运行 45 题真实大模型路由与 LLM-as-a-Judge 量化评测
uv run python eval/run_eval.py

# 6. 修改提示词或知识库后一键清空 Redis 问答缓存
docker exec djk-redis redis-cli FLUSHDB
```

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:7C3AED,35:0284C7,70:0D9488,100:042F2E&height=110&section=footer" width="100%" alt="Footer Wave" />
</div>
