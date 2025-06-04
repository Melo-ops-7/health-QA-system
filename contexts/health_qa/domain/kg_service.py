"""固定 18 类 + 药品厂商知识图谱领域服务（纯领域逻辑，仅依赖 GraphStorePort）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from contexts.health_qa.domain.entity_extractor import EntityExtractor
from contexts.health_qa.domain.intent_classifier import ClassifiedIntent, classify_fixed_intent
from contexts.health_qa.domain.ports import GraphStorePort
from core.logging import logger
from schemas.qa import SourceItem

MAX_ITEMS_PER_LIST = 15


@dataclass
class KGQueryResult:
    matched: bool
    answer: str = ""
    intents: List[str] = field(default_factory=list)
    entities: Dict[str, List[str]] = field(default_factory=dict)
    sources: List[SourceItem] = field(default_factory=list)
    raw_facts: List[str] = field(default_factory=list)


class KGQAService:
    def __init__(self, graph_port: GraphStorePort, extractor: EntityExtractor):
        self.graph = graph_port
        self.extractor = extractor

    def query(self, question: str) -> KGQueryResult:
        entities = self.extractor.extract(question)  # 前缀树 O(n) 实体提取
        classified: ClassifiedIntent = classify_fixed_intent(question, entities)  # 映射到 18 类固定图谱意图
        if not classified.intents:
            return KGQueryResult(matched=False, entities=entities, intents=[])

        sections: List[str] = []
        sources: List[SourceItem] = []
        raw_facts: List[str] = []

        for intent in classified.intents:  # 逐意图执行参数化只读 Cypher 并汇总结果与溯源依据
            sec, srcs, facts = self._execute_intent(intent, classified.entities)
            if sec:
                sections.append(sec)
                sources.extend(srcs)
                raw_facts.extend(facts)

        if not sections:
            return KGQueryResult(
                matched=False,
                entities=classified.entities,
                intents=classified.intents,
            )

        unique_sources = list({(s.type, s.name, s.location): s for s in sources}.values())  # 来源条目按三元组去重
        return KGQueryResult(
            matched=True,
            answer="\n\n".join(sections),
            intents=classified.intents,
            entities=classified.entities,
            sources=unique_sources,
            raw_facts=raw_facts,
        )

    def query_drug_producers(self, drug_names: List[str]) -> KGQueryResult:
        """多跳工具专用：根据一组药品名批量查询对应的生产厂商/在售品牌（Drug -[:drugs_of]-> Producer）。"""
        clean_drugs = [str(d).strip() for d in drug_names if d and str(d).strip()][:15]
        if not clean_drugs:
            return KGQueryResult(matched=False)

        lines: List[str] = []
        sources: List[SourceItem] = []
        facts: List[str] = []

        rows = self.graph.execute_readonly(  # UNWIND 批量一次查出所有药品的厂商，避免 N+1 次往返
            """
            UNWIND $drugs AS drug_name
            MATCH (d:Drug {name: drug_name})-[:drugs_of]->(p:Producer)
            RETURN d.name AS drug, collect(DISTINCT p.name)[0..8] AS producers
            """,
            {"drugs": clean_drugs},
        )
        for r in rows:
            drug = r["drug"]
            prods = r["producers"] or []
            if prods:
                text = f"【{drug}】相关生产厂商/在售品牌包括：{self._format_list(prods)}。"
                lines.append(text)
                facts.append(text)
                sources.append(SourceItem(type="kg", name=drug, source="星邻大健康知识图谱", location="Drug->drugs_of", content=text[:2500]))

        if not lines:
            return KGQueryResult(matched=False)
        return KGQueryResult(
            matched=True,
            answer="\n".join(lines),
            intents=["drug_producer"],
            sources=sources,
            raw_facts=facts,
        )

    def _entities_of(self, entities: Dict[str, List[str]], label: str) -> List[str]:
        return [name for name, labels in entities.items() if label in labels]

    def _format_list(self, items: List[str]) -> str:
        clean = list(dict.fromkeys(str(x).strip() for x in items if x and str(x).strip()))
        if not clean:
            return ""
        if len(clean) > MAX_ITEMS_PER_LIST:
            return "、".join(clean[:MAX_ITEMS_PER_LIST]) + f" 等（共 {len(clean)} 项）"
        return "、".join(clean)

    def _execute_intent(
        self, intent: str, entities: Dict[str, List[str]]
    ) -> Tuple[str, List[SourceItem], List[str]]:
        lines: List[str] = []
        sources: List[SourceItem] = []
        facts: List[str] = []

        try:
            if intent == "disease_symptom":
                for d in self._entities_of(entities, "Disease"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease {name: $name})-[:has_symptom]->(n:Symptom) RETURN n.name AS val",
                        {"name": d},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{d}】常见相关症状包括：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=d, source="星邻大健康知识图谱", location="Disease->has_symptom", content=text[:2500]))

            elif intent == "symptom_disease":
                for s in self._entities_of(entities, "Symptom"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease)-[:has_symptom]->(n:Symptom {name: $name}) RETURN m.name AS val LIMIT 30",
                        {"name": s},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"出现【{s}】症状时，可能相关的疾病包括：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=s, source="星邻大健康知识图谱", location="Symptom<-has_symptom", content=text[:2500]))

            elif intent in {
                "disease_cause",
                "disease_prevent",
                "disease_lasttime",
                "disease_cureway",
                "disease_cureprob",
                "disease_easyget",
                "disease_desc",
            }:
                prop_map = {
                    "disease_cause": ("cause", "常见病因"),
                    "disease_prevent": ("prevent", "预防建议"),
                    "disease_lasttime": ("cure_lasttime", "常见治疗周期"),
                    "disease_cureway": ("cure_way", "常见治疗方式"),
                    "disease_cureprob": ("cure_prob", "治愈相关参考信息"),
                    "disease_easyget": ("easy_get", "易感人群"),
                    "disease_desc": ("desc", "基本介绍"),
                }
                prop, label_cn = prop_map[intent]
                for d in self._entities_of(entities, "Disease"):
                    rows = self.graph.execute_readonly(
                        f"MATCH (m:Disease {{name: $name}}) RETURN m.{prop} AS val",
                        {"name": d},
                    )
                    if rows and rows[0]["val"]:
                        val = rows[0]["val"]
                        val_str = self._format_list(val) if isinstance(val, list) else str(val).strip()
                        if val_str:
                            text = f"【{d}】的{label_cn}：{val_str}"
                            lines.append(text)
                            facts.append(text)
                            sources.append(SourceItem(type="kg", name=d, source="星邻大健康知识图谱", location=f"Disease.{prop}", content=text[:2500]))

            elif intent == "disease_acompany":
                for d in self._entities_of(entities, "Disease"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease {name: $name})-[:acompany_with]-(n:Disease) RETURN DISTINCT n.name AS val LIMIT 30",
                        {"name": d},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{d}】可能伴随或引发的并发症包括：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=d, source="星邻大健康知识图谱", location="Disease-acompany_with", content=text[:2500]))

            elif intent == "disease_not_food":
                for d in self._entities_of(entities, "Disease"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease {name: $name})-[:no_eat]->(n:Food) RETURN n.name AS val",
                        {"name": d},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{d}】建议限制/避免食用的食物包括：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=d, source="星邻大健康知识图谱", location="Disease->no_eat", content=text[:2500]))

            elif intent == "disease_do_food":
                for d in self._entities_of(entities, "Disease"):
                    do_rows = self.graph.execute_readonly(
                        "MATCH (m:Disease {name: $name})-[:do_eat]->(n:Food) RETURN n.name AS val",
                        {"name": d},
                    )
                    rec_rows = self.graph.execute_readonly(
                        "MATCH (m:Disease {name: $name})-[:recommand_eat]->(n:Food) RETURN n.name AS val",
                        {"name": d},
                    )
                    do_vals = [r["val"] for r in do_rows]
                    rec_vals = [r["val"] for r in rec_rows]
                    parts = []
                    if do_vals:
                        parts.append(f"适宜食物：{self._format_list(do_vals)}")
                    if rec_vals:
                        parts.append(f"推荐食谱：{self._format_list(rec_vals)}")
                    if parts:
                        text = f"【{d}】饮食推荐参考——" + "；".join(parts) + "。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=d, source="星邻大健康知识图谱", location="Disease->do_eat/recommand_eat", content=text[:2500]))

            elif intent == "food_not_disease":
                for fd in self._entities_of(entities, "Food"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease)-[:no_eat]->(n:Food {name: $name}) RETURN m.name AS val LIMIT 30",
                        {"name": fd},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"患有以下疾病的人群通常建议限制/避免食用【{fd}】：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=fd, source="星邻大健康知识图谱", location="Food<-no_eat", content=text[:2500]))

            elif intent == "food_do_disease":
                for fd in self._entities_of(entities, "Food"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease)-[:do_eat|recommand_eat]->(n:Food {name: $name}) RETURN DISTINCT m.name AS val LIMIT 30",
                        {"name": fd},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{fd}】常见推荐用于以下疾病人群的饮食参考：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=fd, source="星邻大健康知识图谱", location="Food<-do_eat/recommand_eat", content=text[:2500]))

            elif intent == "disease_drug":
                for d in self._entities_of(entities, "Disease"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease {name: $name})-[:command_drug|recommand_drug]->(n:Drug) RETURN DISTINCT n.name AS val LIMIT 30",
                        {"name": d},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{d}】常见相关药品参考包括：{self._format_list(vals)}（具体用药请遵医嘱）。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=d, source="星邻大健康知识图谱", location="Disease->command_drug/recommand_drug", content=text[:2500]))

            elif intent == "drug_disease":
                for dr in self._entities_of(entities, "Drug"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease)-[:command_drug|recommand_drug]->(n:Drug {name: $name}) RETURN DISTINCT m.name AS val LIMIT 30",
                        {"name": dr},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{dr}】常见用于以下疾病相关咨询参考：{self._format_list(vals)}（具体适应症请以说明书及医嘱为准）。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=dr, source="星邻大健康知识图谱", location="Drug<-command_drug/recommand_drug", content=text[:2500]))

            elif intent == "drug_producer":
                drugs = self._entities_of(entities, "Drug")
                prod_res = self.query_drug_producers(drugs)
                if prod_res.matched:
                    lines.append(prod_res.answer)
                    facts.extend(prod_res.raw_facts)
                    sources.extend(prod_res.sources)

            elif intent == "disease_check":
                for d in self._entities_of(entities, "Disease"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease {name: $name})-[:need_check]->(n:Check) RETURN n.name AS val",
                        {"name": d},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{d}】通常涉及的相关检查项目包括：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=d, source="星邻大健康知识图谱", location="Disease->need_check", content=text[:2500]))

            elif intent == "check_disease":
                for ck in self._entities_of(entities, "Check"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease)-[:need_check]->(n:Check {name: $name}) RETURN m.name AS val LIMIT 30",
                        {"name": ck},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{ck}】常用于辅助检查以下相关疾病：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=ck, source="星邻大健康知识图谱", location="Check<-need_check", content=text[:2500]))

            elif intent == "disease_department":
                for d in self._entities_of(entities, "Disease"):
                    rows = self.graph.execute_readonly(
                        "MATCH (m:Disease {name: $name})-[:belongs_to]->(n:Department) RETURN n.name AS val",
                        {"name": d},
                    )
                    vals = [r["val"] for r in rows]
                    if vals:
                        text = f"【{d}】所属参考科室为：{self._format_list(vals)}。"
                        lines.append(text)
                        facts.append(text)
                        sources.append(SourceItem(type="kg", name=d, source="星邻大健康知识图谱", location="Disease->belongs_to", content=text[:2500]))
        except Exception as exc:
            logger.warning("KG 查询意图 %s 失败: %s", intent, type(exc).__name__)
            raise

        return "\n".join(lines), sources, facts
