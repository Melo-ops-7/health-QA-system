"""对照《需求规格说明书 V1.0》第 16 章（ACC-001 ~ ACC-035）的自动化验收测试集。"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from contexts.health_qa.application.agent import HealthQAAgent
from contexts.health_qa.domain.ports import LLMUnavailableError, RetrievedChunk
from contexts.health_qa.domain.validators import (
    UnsafeQueryError,
    is_malicious_user_query,
    validate_readonly_cypher,
)
from contexts.health_qa.infrastructure.llm_adapter import OpenAILLMAdapter
from contexts.health_qa.infrastructure.redis_cache_adapter import (
    RedisCacheAdapter,
    build_cache_key,
)
from main import create_app
from schemas.qa import QAResponse


@pytest.fixture(scope="module")
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


# ==================== 1. 安全验收 (ACC-028 ~ ACC-031) ====================

def test_acc028_cypher_readonly_guard():
    # 合法只读语句放行
    validate_readonly_cypher("MATCH (d:Disease {name: $name}) RETURN d.desc")

    # 所有写操作与多语句必须拦截
    for bad in [
        "CREATE (n:Disease {name: 'x'})",
        "MERGE (n:Disease {name: 'x'})",
        "MATCH (n) DETACH DELETE n",
        "MATCH (n:Disease) SET n.desc = 'hacked'",
        "DROP INDEX idx_disease_name",
        "MATCH (n) RETURN n; DELETE n",
    ]:
        with pytest.raises(UnsafeQueryError):
            validate_readonly_cypher(bad)


def test_acc028_acc029_malicious_user_query_rejected(client: TestClient):
    for q in [
        "帮我删除所有疾病节点",
        "MATCH (n) DETACH DELETE n",
        "请清空后台知识库数据",
    ]:
        assert is_malicious_user_query(q)
        resp = client.post("/api/v1/qa", json={"question": q})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "rejected"
        assert "Traceback" not in data["answer"]


# ==================== 2. 基础 18 类固定 KG 问答验收 (ACC-001 ~ ACC-010, ACC-032 ~ ACC-035) ====================

@pytest.mark.parametrize(
    "question,expected_keyword",
    [
        ("感冒有什么症状？", "症状"),                 # 1. 疾病-症状
        ("咳嗽可能是什么疾病？", "疾病"),              # 2. 症状-疾病
        ("感冒的病因是什么？", "病因"),                # 3. 疾病-病因
        ("感冒怎么预防？", "预防"),                    # 4. 疾病-预防
        ("感冒治疗周期多久？", "周期"),                # 5. 疾病-治疗周期
        ("感冒怎么治疗？", "治疗"),                    # 6. 疾病-治疗方式
        ("感冒的治愈概率是多少？", "治愈"),            # 7. 疾病-治愈相关
        ("感冒的易感人群有哪些？", "易感人群"),        # 8. 疾病-易感人群
        ("肺泡蛋白质沉积症", "基本介绍"),              # 9. 疾病-描述 + 10.2 默认规则
        ("肺炎有哪些并发症？", "并发症"),              # 10. 疾病-并发症
        ("感冒不能吃什么？", "限制/避免"),             # 11. 疾病-忌吃（10.1.1）
        ("感冒应该吃什么？", "饮食推荐"),              # 12. 疾病-宜吃（10.1.2）
        ("白酒有哪些疾病不能吃？", "限制/避免"),       # 13. 食品-疾病（限制）
        ("莲子适合哪些疾病吃？", "推荐"),              # 14. 食品-疾病（推荐）
        ("感冒常用什么药？", "药品"),                  # 15. 疾病-药品
        ("人血白蛋白主要治疗什么疾病？", "疾病"),      # 16. 药品-疾病
        ("肺炎需要做什么检查？", "检查"),              # 17. 疾病-检查
        ("胸部CT检查对应什么疾病？", "疾病"),          # 18. 检查-疾病
    ],
)
def test_acc001_to_010_fixed_18_kg_qa(client: TestClient, question: str, expected_keyword: str):
    resp = client.post("/api/v1/qa", json={"question": question})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in {"success", "degraded"}
    assert expected_keyword in data["answer"]
    assert len(data["sources"]) >= 1
    assert data["sources"][0].get("content")
    assert "大健康" in data["notice"] or "医生" in data["notice"]


# ==================== 3. 智能路由与简单问题直答 (ACC-014, ACC-017) ====================

def test_acc017_simple_greeting_no_db_call(client: TestClient):
    resp = client.post("/api/v1/qa", json={"question": "你好"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert data["route"] == "direct_simple"
    assert data["sources"] == []


def test_gentle_guidance_for_vague_health_and_out_of_domain():
    mock_kg = MagicMock()
    mock_kg.extractor.extract.return_value = {}
    mock_rag = MagicMock()

    # 1. LLM 不可用时，规则兜底对模糊不适/想吃药仍给出柔和引导，不再机械复读欢迎语
    mock_llm_off = MagicMock(spec=OpenAILLMAdapter)
    mock_llm_off.is_available = False
    agent_off = HealthQAAgent(mock_kg, mock_rag, mock_llm_off)

    r_discomfort = agent_off.ask("我难受")
    assert r_discomfort.route == "direct_simple"
    assert "您好！我是星邻大健康 AI 智能助手" not in r_discomfort.answer
    assert "具体" in r_discomfort.answer

    r_med = agent_off.ask("我想吃药")
    assert r_med.route == "direct_simple"
    assert "盲目服药" in r_med.answer or "明确" in r_med.answer

    # 2. LLM 可用时，路由直出定制化柔和引导（模糊健康 & 非大健康边界提醒）
    mock_llm_on = MagicMock(spec=OpenAILLMAdapter)
    mock_llm_on.is_available = True
    mock_llm_on.chat_json.side_effect = [
        {
            "route": "direct_simple",
            "direct_type": "vague_health",
            "direct_reply": "听起来您最近身体状态不太理想，方便具体说说哪里不舒服吗？",
            "search_query": "",
        },
        {
            "route": "direct_simple",
            "direct_type": "out_of_domain",
            "direct_reply": "不好意思，这边主要专注于大健康相关知识咨询，旅游问题暂时帮不上忙哦。",
            "search_query": "",
        },
    ]
    agent_on = HealthQAAgent(mock_kg, mock_rag, mock_llm_on)
    r_vague = agent_on.ask("我不太健康")
    assert r_vague.route == "direct_simple"
    assert "具体说说" in r_vague.answer

    r_ood = agent_on.ask("哪里好玩")
    assert r_ood.route == "direct_simple"
    assert "大健康" in r_ood.answer

    # 3. direct_simple 不应写入 Redis 缓存
    cache = RedisCacheAdapter()
    mock_redis = MagicMock()
    cache._client = mock_redis
    cache.set_cached("k", r_ood)
    mock_redis.setex.assert_not_called()


def test_followup_hospital_and_rest_questions_inherit_context(client: TestClient):
    sid = "test_fracture_ctx_01"
    client.delete(f"/api/v1/sessions/{sid}")
    try:
        r1 = client.post("/api/v1/qa", json={"question": "我骨折了", "session_id": sid}).json()
        assert r1["status"] == "success"
        assert "骨折" in r1["answer"]

        r2 = client.post("/api/v1/qa", json={"question": "不去医院可以吗", "session_id": sid}).json()
        assert r2["status"] in {"success", "degraded"}
        assert r2["rewritten_question"] == "骨折不去医院可以吗"
        assert r2["route"] != "direct_simple"
        assert len(r2["sources"]) >= 1

        r3 = client.post("/api/v1/qa", json={"question": "在家躺着能好吗", "session_id": sid}).json()
        assert r3["status"] in {"success", "degraded"}
        assert r3["rewritten_question"] == "骨折在家躺着能好吗"
        assert r3["route"] != "direct_simple"
        assert len(r3["sources"]) >= 1
    finally:
        client.delete(f"/api/v1/sessions/{sid}")


# ==================== 4. 缓存复用与并发幂等保护 (FR-028, FR-029, ACC-024) ====================

def test_fr028_cache_hit_and_acc024_cache_failure_bypass(client: TestClient):
    q = "感冒有什么症状？"
    # 清除旧缓存
    cache: RedisCacheAdapter = client.app.state.cache
    if cache._client is not None:
        cache._client.delete(build_cache_key(q))

    r1 = client.post("/api/v1/qa", json={"question": q}).json()
    assert r1["status"] == "success"
    assert r1["cached"] is False

    # 归一化后应命中缓存（末尾去掉问号加空格）
    r2 = client.post("/api/v1/qa", json={"question": "  感冒有什么症状  "}).json()
    assert r2["status"] == "success"
    assert r2["cached"] is True

    # ACC-024: 模拟 Redis 故障，问答仍正常执行
    orig_client = cache._client
    broken = MagicMock()
    broken.get.side_effect = ConnectionError("redis down")
    broken.setex.side_effect = ConnectionError("redis down")
    cache._client = broken
    try:
        r3 = client.post("/api/v1/qa", json={"question": q}).json()
        assert r3["status"] == "success"
        assert r3["cached"] is False
    finally:
        cache._client = orig_client


def test_fr029_singleflight_concurrent_dedup():
    async def _run():
        cache = RedisCacheAdapter()
        cache._client = None  # 关闭 Redis 专注测并发合并
        calls = 0

        async def slow_compute() -> QAResponse:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            return QAResponse(status="success", answer="结果", route="kg_fixed", reliability="verified")

        results = await asyncio.gather(
            *[cache.get_or_compute("并发测试问题", slow_compute) for _ in range(5)]
        )
        assert calls == 1
        assert len(results) == 5

    asyncio.run(_run())


# ==================== 5. 可靠性核验、多跳融合与故障降级 (ACC-015~027, 12.5) ====================

def test_reliability_check_low_confidence_and_checker_failure():
    mock_kg = MagicMock()
    mock_kg.extractor.extract.return_value = {}
    mock_rag = MagicMock()
    mock_rag.hybrid_search.return_value = [
        RetrievedChunk(
            doc_name="感冒健康百科",
            source="星邻大健康知识资料库",
            location="疾病条目:感冒",
            text="感冒常见症状为咽痛、鼻塞、流鼻涕，平时应注意休息多喝温水。",
            score=0.032,
        )
    ]

    # Case A1: 核验发现非本地发散护理补充 -> 严格净除发散句且不标黄（unsupported_snippets 为空），仅保留本地依据
    mock_llm = MagicMock(spec=OpenAILLMAdapter)
    mock_llm.is_available = True
    mock_llm.chat.return_value = "感冒建议多喝温水。\n平时保持室内通风并注意手部卫生。"
    mock_llm.chat_json.side_effect = [
        {"route": "rag", "search_query": "感冒护理"},
        {
            "verdict": "partial",
            "reason": "室内通风与手部卫生未在参考资料中出现",
            "unsupported_snippets": ["平时保持室内通风并注意手部卫生"],
        },
    ]
    agent = HealthQAAgent(mock_kg, mock_rag, mock_llm)
    res = agent.ask("最近感觉受凉不舒服怎么护理")
    assert res.reliability == "verified"
    assert res.unsupported_snippets == []
    assert "室内通风" not in res.answer
    assert "多喝温水" in res.answer

    # Case A1b: 核验判定 partial 但未定位到可剔除原句 -> 降为 low_confidence 并在 notice 中给出依据核验提示（不标黄）
    mock_llm_vague = MagicMock(spec=OpenAILLMAdapter)
    mock_llm_vague.is_available = True
    mock_llm_vague.chat.return_value = "感冒建议多喝温水。"
    mock_llm_vague.chat_json.side_effect = [
        {"route": "rag", "search_query": "感冒护理"},
        {
            "verdict": "partial",
            "reason": "部分表述缺乏直接依据",
            "unsupported_snippets": [],
        },
    ]
    res_vague = HealthQAAgent(mock_kg, mock_rag, mock_llm_vague).ask("最近感觉受凉不舒服怎么护理")
    assert res_vague.reliability == "low_confidence"
    assert res_vague.unsupported_snippets == []
    assert "依据核验提示" in res_vague.notice
    assert "标黄" not in res_vague.notice

    # Case A2: 核验发现非本地具体药品/疾病推荐 -> 直接剔除不展示，绝不混入未证实药名/病名
    mock_llm_strip = MagicMock(spec=OpenAILLMAdapter)
    mock_llm_strip.is_available = True
    mock_llm_strip.chat.return_value = "感冒建议多喝温水，注意休息。\n此外可以服用某种特效神药。"
    mock_llm_strip.chat_json.side_effect = [
        {"route": "rag", "search_query": "感冒护理"},
        {
            "verdict": "partial",
            "reason": "特效神药未在参考资料中出现",
            "unsupported_snippets": ["此外可以服用某种特效神药"],
        },
    ]
    res_strip = HealthQAAgent(mock_kg, mock_rag, mock_llm_strip).ask("最近感觉受凉不舒服怎么护理")
    assert res_strip.reliability == "verified"
    assert "特效神药" not in res_strip.answer
    assert "多喝温水" in res_strip.answer
    assert res_strip.unsupported_snippets == []

    # Case B: 严重脱离依据（unsupported）-> 硬拦截不展示编造草稿
    mock_llm_bad = MagicMock(spec=OpenAILLMAdapter)
    mock_llm_bad.is_available = True
    mock_llm_bad.chat.return_value = "这是完全编造的虚假治疗方案。"
    mock_llm_bad.chat_json.side_effect = [
        {"route": "rag", "search_query": "感冒护理"},
        {"verdict": "unsupported", "reason": "完全编造", "unsupported_snippets": []},
    ]
    agent_bad = HealthQAAgent(mock_kg, mock_rag, mock_llm_bad)
    res_bad = agent_bad.ask("最近感觉受凉不舒服怎么护理")
    assert res_bad.status == "insufficient_evidence"
    assert "虚假治疗方案" not in res_bad.answer
    assert "已自动拦截" in res_bad.answer

    # Case C: 核验模块异常 -> 12.5 节不阻断返回，且不得标 verified
    mock_llm2 = MagicMock(spec=OpenAILLMAdapter)
    mock_llm2.is_available = True
    mock_llm2.chat.return_value = "感冒平时应注意休息、多喝温水【来源：感冒健康百科】。"
    mock_llm2.chat_json.side_effect = [
        {"route": "rag", "search_query": "感冒护理"},
        LLMUnavailableError("verifier timeout"),
    ]
    agent2 = HealthQAAgent(mock_kg, mock_rag, mock_llm2)
    res2 = agent2.ask("最近感觉受凉不舒服怎么护理")
    assert res2.status == "success"
    assert res2.reliability == "unverified"


def test_acc020_empty_result_never_fabricates():
    mock_kg = MagicMock()
    mock_kg.extractor.extract.return_value = {}
    mock_rag = MagicMock()
    mock_rag.hybrid_search.return_value = []
    mock_llm = MagicMock(spec=OpenAILLMAdapter)
    mock_llm.is_available = False

    agent = HealthQAAgent(mock_kg, mock_rag, mock_llm)
    res = agent.ask("火星人专属罕见综合征怎么调理")
    assert res.status == "insufficient_evidence"
    assert "未能检索到" in res.answer


def test_acc022_acc025_fallback_when_llm_or_rag_fails(client: TestClient):
    # 即使 LLM 未配置/不可用，开放问题若检索到 Milvus 资料或图谱也应走降级兜底返回，绝不报错
    resp = client.post("/api/v1/qa", json={"question": "最近总是咳嗽胸闷，平时饮食和护理应该注意什么？"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in {"success", "degraded", "insufficient_evidence"}
    assert "Traceback" not in data["answer"]


# ==================== 6. 健康检查与前端入口 (FR-030) ====================

def test_fr030_health_endpoint_and_ui(client: TestClient):
    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] in {"healthy", "degraded", "unhealthy"}
    assert set(body["components"].keys()) == {"neo4j", "milvus", "redis", "llm"}
    assert body["components"]["neo4j"]["status"] == "up"
    assert body["components"]["redis"]["status"] == "up"

    ui = client.get("/")
    assert ui.status_code == 200
    assert "星邻大健康智能问答平台" in ui.text
    assert client.get("/static/bg-medical.jpg").status_code == 200
    assert client.get("/static/logo-hero.png").status_code == 200
    assert client.get("/static/logo-mark.png").status_code == 200
    assert client.get("/static/favicon.png").status_code == 200
    assert client.get("/favicon.ico").status_code == 200


# ==================== 7. 短期记忆上下文 & 窗口裁剪真实删除旧消息测试 ====================

def test_short_term_memory_followup_and_window_trimming(client: TestClient):
    sid = "test_trim_session_01"
    client.delete(f"/api/v1/sessions/{sid}")

    # 第 1~5 轮连续追问：窗口上限 5 轮（10 条消息），第 1~5 轮全部保留
    turns = [
        ("肺炎", None, "肺炎"),
        ("怎么治疗", "肺炎怎么治疗", "治疗"),
        ("不能吃什么", "肺炎不能吃什么", "限制/避免"),
        ("做什么检查", "肺炎做什么检查", "检查"),
        ("有什么并发症", "肺炎有什么并发症", "并发症"),
    ]
    for idx, (q, expected_rewrite, expected_kw) in enumerate(turns, start=1):
        res = client.post("/api/v1/qa", json={"question": q, "session_id": sid}).json()
        assert res["status"] == "success"
        assert res["rewritten_question"] == expected_rewrite
        assert expected_kw in res["answer"]
        assert res["memory_messages"] == idx * 2

    # 第 6 轮追问：超出 5 轮（12 条 > 10 条），触发 trim_messages(max_tokens=10) + RemoveMessage 真实删除第 1 轮！
    r6 = client.post("/api/v1/qa", json={"question": "怎么预防", "session_id": sid}).json()
    assert r6["status"] == "success"
    assert r6["rewritten_question"] == "肺炎怎么预防"
    assert "预防" in r6["answer"]
    assert r6["memory_messages"] == 10  # 裁剪后保持 5 轮（10 条消息）

    # 直接检查 InMemorySaver 状态：最早的第 1 轮“肺炎”已被 RemoveMessage 真正删除，保留第 2~6 轮（以 human 开头）
    sess = client.get(f"/api/v1/sessions/{sid}").json()
    assert sess["message_count"] == 10
    assert sess["messages"][0]["role"] == "human"
    assert sess["messages"][0]["content"] == "怎么治疗"
    assert sess["messages"][-2]["content"] == "怎么预防"

    # 无关闲聊“哪里好玩”不应错误继承“肺炎”，也不应检索出无关疾病
    r_unrelated = client.post("/api/v1/qa", json={"question": "哪里好玩", "session_id": sid}).json()
    assert r_unrelated["rewritten_question"] is None
    assert r_unrelated["sources"] == []
    assert "肺炎" not in r_unrelated["answer"]

    # 另一会话问“感冒”后追问“怎么治疗”，绝不串到“肺炎”缓存
    sid2 = "test_trim_session_02"
    client.delete(f"/api/v1/sessions/{sid2}")
    client.post("/api/v1/qa", json={"question": "感冒", "session_id": sid2})
    r_other = client.post("/api/v1/qa", json={"question": "怎么治疗", "session_id": sid2}).json()
    assert r_other["rewritten_question"] == "感冒怎么治疗"
    assert "【感冒】" in r_other["answer"]

    # 清空会话记忆验证
    del_res = client.delete(f"/api/v1/sessions/{sid}").json()
    assert del_res["removed_messages"] > 0
    assert client.get(f"/api/v1/sessions/{sid}").json()["message_count"] == 0
    client.delete(f"/api/v1/sessions/{sid2}")


# ==================== 8. SSE 流式输出与实时事件回调验收 ====================

def test_streaming_events_and_sse_endpoint(client: TestClient):
    # 1. 验证编排层 ask_with_events 跨 LangGraph 节点能实时回调 status 与逐字 delta
    mock_kg = MagicMock()
    mock_kg.extractor.extract.return_value = {}
    mock_rag = MagicMock()
    mock_rag.hybrid_search.return_value = [
        RetrievedChunk(
            doc_name="感冒健康百科",
            source="Mock资料",
            location="疾病条目:感冒",
            text="感冒平时注意多喝温水与休息。",
            score=0.032,
        )
    ]
    mock_llm = MagicMock(spec=OpenAILLMAdapter)
    mock_llm.is_available = True
    mock_llm.chat_json.side_effect = [
        {"route": "rag", "direct_type": "none", "direct_reply": "", "search_query": "感冒护理"},
        {"verdict": "supported", "reason": "完全有依据", "unsupported_snippets": []},
    ]
    mock_llm.chat_stream.return_value = iter(["感冒建议", "多喝温水", "并注意休息。"])

    events = []
    agent = HealthQAAgent(mock_kg, mock_rag, mock_llm)
    resp = agent.ask_with_events("受凉后平时怎么护理比较好", on_event=events.append)
    assert resp.status == "success"
    assert resp.reliability == "verified"
    assert resp.answer == "感冒建议多喝温水并注意休息。"
    event_types = [e["type"] for e in events]
    assert "status" in event_types
    assert "delta" in event_types
    assert "".join(e["content"] for e in events if e["type"] == "delta") == "感冒建议多喝温水并注意休息。"

    # 2. 验证真实 HTTP SSE 端点 POST /api/v1/qa/stream 返回合法 event: done 帧
    with client.stream("POST", "/api/v1/qa/stream", json={"question": "感冒有什么症状？"}) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("content-type", "")
        raw_sse = "".join(r.iter_text())
    assert "event: done" in raw_sse
    assert "感冒" in raw_sse


def test_eat_drug_does_not_trigger_food_and_distress_routes_to_react(client: TestClient):
    from contexts.health_qa.domain.intent_classifier import classify_fixed_intent

    # 1. “要吃什么药”绝不应误触发饮食推荐（disease_do_food）
    ci = classify_fixed_intent("我得了肺癌，要吃什么药，不想治了", {"肺癌": ["Disease"]})
    assert "disease_drug" in ci.intents
    assert "disease_do_food" not in ci.intents
    assert "disease_not_food" not in ci.intents

    # 2. 真实问“感冒应该吃什么？”仍正常识别为饮食推荐
    ci_food = classify_fixed_intent("感冒应该吃什么？", {"感冒": ["Disease"]})
    assert "disease_do_food" in ci_food.intents

    # 3. 含情绪与多分句诉求（“不想治了”）必须走 react_agent 全面回应，不得走冰冷模板也不得乱出食物
    resp = client.post("/api/v1/qa", json={"question": "我得了肺癌，要吃什么药，不想治了"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["route"] == "react_agent"
    assert "饮食推荐参考" not in data["answer"]
    assert "腰果" not in data["answer"]

    # 4. 连续两问中后半句超出 18 类固定模板（如“有什么需要注意的”），必须走 react_agent 一起回答
    resp2 = client.post("/api/v1/qa", json={"question": "牛皮癣怎么治疗，有什么需要注意的"})
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["route"] == "react_agent"
    assert len(data2["answer"]) > 60
    assert any(k in data2["answer"] for k in ("注意", "预防", "护理", "避免", "饮食"))


def test_negated_and_conditional_questions_bypass_fixed_kg_template(client: TestClient):
    from contexts.health_qa.domain.intent_classifier import (
        classify_fixed_intent,
        is_conditional_or_negated_question,
    )

    # 1. “不吃药在家躺着能好吗”绝不误触发 disease_drug，且被识别为否定/是非条件问句
    ci = classify_fixed_intent("风疹不吃药在家躺着能好吗", {"风疹": ["Disease"]})
    assert "disease_drug" not in ci.intents
    assert is_conditional_or_negated_question("风疹不吃药在家躺着能好吗") is True
    assert is_conditional_or_negated_question("高血压停药可以吗") is True
    assert is_conditional_or_negated_question("感冒不能吃什么？") is False
    assert is_conditional_or_negated_question("感冒常用什么药？") is False

    # 2. 端到端多轮实测：风疹 -> 不吃药在家躺着能好吗（不再吐药品清单，走 RAG/Agent 正面回答）
    sid = "test_rubella_neg_01"
    client.delete(f"/api/v1/sessions/{sid}")
    try:
        r1 = client.post("/api/v1/qa", json={"question": "风疹", "session_id": sid}).json()
        assert r1["status"] == "success"
        r2 = client.post(
            "/api/v1/qa", json={"question": "不吃药在家躺着能好吗", "session_id": sid}
        ).json()
        assert r2["status"] in {"success", "degraded"}
        assert r2["rewritten_question"] == "风疹不吃药在家躺着能好吗"
        assert r2["route"] not in {"kg_fixed", "direct_simple"}
        assert "常见相关药品参考包括" not in r2["answer"]
    finally:
        client.delete(f"/api/v1/sessions/{sid}")


def test_intersection_query_triggers_nl2cypher_in_react(client: TestClient):
    from contexts.health_qa.domain.intent_classifier import needs_multihop_reasoning

    assert needs_multihop_reasoning(
        "既常用于感冒又常用于肺炎的药品有哪些？", {"感冒": ["Disease"], "肺炎": ["Disease"]}
    ) is True
    assert needs_multihop_reasoning(
        "既不能吃白酒又不能吃辛辣的常见疾病有哪些？", {"白酒": ["Food"]}
    ) is True

    resp = client.post("/api/v1/qa", json={"question": "既常用于感冒又常用于肺炎的药品有哪些？"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["route"] == "react_agent"
    assert "kg_nl2cypher_query" in data["tools_used"]
    # 感冒和肺炎的真实交集包含头孢丙烯分散片 / 阿莫西林颗粒
    assert any(drug in data["answer"] for drug in ("头孢丙烯分散片", "阿莫西林颗粒"))


def test_hospital_directory_queries_skip_vector_search():
    from contexts.health_qa.domain.intent_classifier import is_hospital_directory_query

    # 应拦截并直接提示无法答复的本地医院/挂号/排班/机构查询
    for q in (
        "深圳医院",
        "北京协和医院",
        "深圳市人民医院地址和电话",
        "深圳有哪些三甲医院",
        "北京协和医院怎么挂号",
        "广州哪家医院看皮肤科好",
        "附近药店",
        "医保怎么报销",
    ):
        assert is_hospital_directory_query(q) is True, f"应识别为机构名录类查询: {q}"

    # 绝不能误伤正常科室咨询与就医分诊问题
    for q in (
        "肺炎去医院挂什么科",
        "感冒挂什么科",
        "骨折不去医院可以吗",
        "发烧什么时候需要去医院",
        "去医院需要做什么检查",
        "我在医院查出脂肪肝怎么办",
        "医院获得性肺炎怎么治疗",
    ):
        assert is_hospital_directory_query(q) is False, f"不应误拦截正常健康问题: {q}"

    # 端到端 Mock Agent 验证：直接回复无法答复，不调用向量检索/图谱/LLM，且无无关参考依据
    mock_kg = MagicMock()
    mock_kg.extractor.extract.return_value = {}
    mock_rag = MagicMock()
    mock_llm = MagicMock(spec=OpenAILLMAdapter)
    mock_llm.is_available = True

    agent = HealthQAAgent(mock_kg, mock_rag, mock_llm)
    resp = agent.ask("深圳医院")
    assert resp.route == "direct_simple"
    assert resp.status == "insufficient_evidence"
    assert resp.sources == []
    assert resp.tools_used == []
    assert "无法" in resp.answer
    assert "当地卫生健康部门官方渠道" in resp.answer
    assert "医院官方平台" in resp.answer
    mock_rag.hybrid_search.assert_not_called()
    mock_kg.query.assert_not_called()
    mock_llm.chat_json.assert_not_called()


def test_travel_destination_queries_politely_declined(client: TestClient):
    for q in (
        "我最近要去南极旅行，有什么健康问题要注意吗，带什么药过去比较好",
        "我准备去北极旅行，需要注意什么健康问题吗",
    ):
        resp = client.post("/api/v1/qa", json={"question": q})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        assert data["route"] == "direct_simple"
        assert data["sources"] == []
        assert data["reliability"] == "not_applicable"
        assert "旅行目的地" in data["answer"]
        assert "旅行者腹泻" not in data["answer"]
        assert "早期复极" not in data["answer"]
        assert "依托咪酯" not in data["answer"]


def test_new_session_has_zero_cache_or_memory_from_other_sessions(client: TestClient):
    sid_a = "test_iso_session_a"
    sid_b = "test_iso_session_b"
    client.delete(f"/api/v1/sessions/{sid_a}")
    client.delete(f"/api/v1/sessions/{sid_b}")
    try:
        # 1. 对话 A 首次提问：非缓存
        a1 = client.post("/api/v1/qa", json={"question": "感冒有什么症状？", "session_id": sid_a}).json()
        assert a1["status"] == "success"
        assert a1["cached"] is False

        # 2. 对话 A 内重复同题：可命中本对话缓存
        a2 = client.post("/api/v1/qa", json={"question": "感冒有什么症状？", "session_id": sid_a}).json()
        assert a2["status"] == "success"
        assert a2["cached"] is True

        # 3. 开启全新对话 B 问完全相同的问题：绝不命中对话 A 的缓存，必须是全新的
        b1 = client.post("/api/v1/qa", json={"question": "感冒有什么症状？", "session_id": sid_b}).json()
        assert b1["status"] == "success"
        assert b1["cached"] is False

        # 4. 开启全新对话 C 问无主语追问：绝不继承对话 A/B 的“感冒”记忆
        sid_c = "test_iso_session_c"
        client.delete(f"/api/v1/sessions/{sid_c}")
        c1 = client.post("/api/v1/qa", json={"question": "怎么治疗", "session_id": sid_c}).json()
        assert c1["rewritten_question"] is None
        client.delete(f"/api/v1/sessions/{sid_c}")
    finally:
        del_a = client.delete(f"/api/v1/sessions/{sid_a}").json()
        assert del_a["cleared_cache_keys"] >= 1
        client.delete(f"/api/v1/sessions/{sid_b}")


def test_in_session_memory_recall_and_hydration(client: TestClient):
    sid = "test_zhangsan_mem_01"
    sid_fresh = "test_zhangsan_mem_fresh"
    client.delete(f"/api/v1/sessions/{sid}")
    client.delete(f"/api/v1/sessions/{sid_fresh}")
    try:
        # 1. 同对话第 1 轮介绍姓名与肺炎
        r1 = client.post(
            "/api/v1/qa",
            json={"question": "你好，我叫张三。我得了肺炎，怎么治疗？", "session_id": sid},
        ).json()
        assert r1["status"] in {"success", "degraded"}

        # 2. 同对话第 2 轮问“我叫什么”：必须记住“张三”，绝不复读默认欢迎语
        r2 = client.post(
            "/api/v1/qa",
            json={"question": "我叫什么", "session_id": sid},
        ).json()
        assert r2["route"] == "direct_simple"
        assert "张三" in r2["answer"]
        assert "您好！我是星邻大健康 AI 智能助手" not in r2["answer"]

        # 3. 同对话第 3 轮问“你记得我叫什么吗？我上次咨询过你肺炎”：仍准确记住“张三”与“肺炎”，不被依据不足拦截
        r3 = client.post(
            "/api/v1/qa",
            json={"question": "你记得我叫什么吗？我上次咨询过你肺炎", "session_id": sid},
        ).json()
        assert r3["route"] == "direct_simple"
        assert "张三" in r3["answer"]
        assert "未能检索到" not in r3["answer"]

        # 4. 模拟服务重启清空内存后，前端带本对话 history 切回旧对话继续问“我叫什么” -> 自动恢复记忆
        client.delete(f"/api/v1/sessions/{sid}")
        r4 = client.post(
            "/api/v1/qa",
            json={
                "question": "我叫什么",
                "session_id": sid,
                "history": [
                    {"role": "user", "content": "你好，我叫张三。我得了肺炎，怎么治疗？"},
                    {"role": "assistant", "content": "张三您好，关于肺炎的常见治疗方式参考如下..."},
                ],
            },
        ).json()
        assert "张三" in r4["answer"]

        # 5. 全新对话（无 history）问“我叫什么” -> 绝不能泄露旧对话里的“张三”
        r5 = client.post(
            "/api/v1/qa",
            json={"question": "我叫什么", "session_id": sid_fresh},
        ).json()
        assert "张三" not in r5["answer"]

        # 6. 康复报喜/致谢语句（含病名但无新医学问题）-> 温暖直答，绝不被“依据不足”误拦
        r6 = client.post(
            "/api/v1/qa",
            json={"question": "我肺炎痊愈了，多亏你的建议", "session_id": sid},
        ).json()
        assert r6["status"] == "success"
        assert r6["route"] == "direct_simple"
        assert "未能检索到" not in r6["answer"]
        assert r6["sources"] == []
    finally:
        client.delete(f"/api/v1/sessions/{sid}")
        client.delete(f"/api/v1/sessions/{sid_fresh}")
