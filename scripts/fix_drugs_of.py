"""修复 Neo4j djk 库中因原建图脚本方向写反导致丢失的 (Drug)-[:drugs_of]->(Producer) 关系。

原始 medical.json 中 drug_detail 格式为：
  "莱士人血白蛋白(人血白蛋白)" -> 括号前是品牌/厂商在售品名(Producer)，括号内是通用药品名(Drug)。
本脚本：
  1. 解析全部有效 drug_detail，提取 (drug_name, producer_name)；
  2. 先清理旧的自环脏边 (p.name = q.name)；
  3. 用 UNWIND 批量 MERGE 缺失的 Drug/Producer 节点及 (Drug)-[:drugs_of {name: '药品厂商'}]->(Producer) 关系。

用法：uv run python scripts/fix_drugs_of.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neo4j import GraphDatabase

from core.config import get_settings

# 匹配 "厂商/品牌品名(通用药品名)"（兼容英文括号与中文全角括号）
_DRUG_DETAIL_RE = re.compile(r"^(.+?)[(（]([^()（）]+)[)）]\s*$")


def extract_drug_producer_pairs(json_path: Path) -> Tuple[Set[str], Set[str], Set[Tuple[str, str]]]:
    drugs: Set[str] = set()
    producers: Set[str] = set()
    pairs: Set[Tuple[str, str]] = set()

    with json_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            for raw in item.get("drug_detail") or []:
                s = str(raw).strip()
                if not s:
                    continue
                m = _DRUG_DETAIL_RE.match(s)
                if not m:
                    continue
                producer_name = m.group(1).strip()
                drug_name = m.group(2).strip()
                if len(drug_name) >= 2 and len(producer_name) >= 2 and drug_name != producer_name:
                    drugs.add(drug_name)
                    producers.add(producer_name)
                    pairs.add((drug_name, producer_name))
    return drugs, producers, pairs


def batch_iter(items: List, size: int = 1000):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def main() -> None:
    settings = get_settings()
    json_path = Path(settings.medical_data_path)
    print(f"正在解析 {json_path} 中的 drug_detail ...")
    drugs, producers, pairs = extract_drug_producer_pairs(json_path)
    print(f"提取完成: Drug={len(drugs)}, Producer={len(producers)}, 有效 (Drug->Producer) 关系={len(pairs)}")

    driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        driver.verify_connectivity()
        with driver.session(database=settings.neo4j_database) as session:
            # 1. 清理之前错误写入的自环脏边 (a.name = b.name)
            del_res = session.run(
                "MATCH (a:Drug)-[r:drugs_of]->(b:Producer) WHERE a.name = b.name DELETE r RETURN count(r) AS deleted"
            ).single()
            print(f"已清理旧自环脏边 drugs_of: {del_res['deleted']} 条")

            # 2. 批量补齐可能缺失的 Drug 与 Producer 节点
            for chunk in batch_iter(list(drugs), 1000):
                session.execute_write(
                    lambda tx, rows: tx.run("UNWIND $rows AS name MERGE (:Drug {name: name})", rows=rows),
                    chunk,
                )
            for chunk in batch_iter(list(producers), 1000):
                session.execute_write(
                    lambda tx, rows: tx.run("UNWIND $rows AS name MERGE (:Producer {name: name})", rows=rows),
                    chunk,
                )

            # 3. 用 UNWIND 批量写入正确方向的 (Drug)-[:drugs_of]->(Producer) 关系
            pair_dicts = [{"drug": d, "producer": p} for d, p in pairs]
            done = 0
            for chunk in batch_iter(pair_dicts, 1000):
                session.execute_write(
                    lambda tx, rows: tx.run(
                        """
                        UNWIND $rows AS row
                        MATCH (d:Drug {name: row.drug}), (p:Producer {name: row.producer})
                        MERGE (d)-[:drugs_of {name: '药品厂商'}]->(p)
                        """,
                        rows=rows,
                    ),
                    chunk,
                )
                done += len(chunk)
                if done % 10000 == 0 or done == len(pair_dicts):
                    print(f"已写入 drugs_of: {done} / {len(pair_dicts)}")

            # 4. 抽检验证
            cnt = session.run("MATCH (:Drug)-[r:drugs_of]->(:Producer) RETURN count(r) AS cnt").single()["cnt"]
            samples = session.run(
                """
                MATCH (dis:Disease {name: '感冒'})-[:command_drug|recommand_drug]->(d:Drug)-[:drugs_of]->(p:Producer)
                RETURN d.name AS drug, collect(DISTINCT p.name)[0..3] AS producers
                LIMIT 5
                """
            ).data()
            print(f"\n修复完成！当前有效 drugs_of 关系总数: {cnt}")
            print("抽检【感冒 -> 药品 -> 厂商】2跳链路:")
            for row in samples:
                print(f"  - {row['drug']} -> {row['producers']}")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
