"""基于前缀树（Trie）的高速中文大健康实体识别器（纯领域逻辑，仅依赖 GraphStorePort）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from contexts.health_qa.domain.ports import ENTITY_LABELS, GraphStorePort
from core.logging import logger

# 常见口语表述 -> 图谱规范实体名映射（目标词均已与 Neo4j 词典核验一致）
COLLOQUIAL_SYNONYMS: Dict[str, str] = {
    "拉肚子": "腹泻",
    "闹肚子": "腹泻",
    "拉稀水": "腹泻",
    "拉稀": "腹泻",
    "窜稀": "腹泻",
    "蹿稀": "腹泻",
    "拉水": "腹泻",
    "睡不着": "失眠",
    "睡不好": "失眠",
    "头疼": "头痛",
    "胃疼": "胃痛",
    "胃胀": "腹胀",
    "肚子胀": "腹胀",
    "肚子疼": "腹痛",
    "肚子痛": "腹痛",
    "嗓子疼": "咽痛",
    "嗓子痛": "咽痛",
    "喉咙痛": "咽痛",
    "喉咙疼": "咽痛",
    "腰疼": "腰痛",
    "膝盖疼": "关节痛",
    "关节疼": "关节痛",
    "喘不上气": "呼吸困难",
    "拉不出": "便秘",
    "大便干结": "便秘",
    "流鼻水": "流鼻涕",
    "没力气": "乏力",
    "浑身无力": "乏力",
    "想吐": "恶心",
    "反胃": "恶心",
    "干呕": "恶心",
    "发热": "发烧",
    "发高烧": "发烧",
    "高烧": "发烧",
    "流鼻血": "鼻出血",
    "烂嘴角": "口角炎",
    "嘴角烂": "口角炎",
    "心慌": "心悸",
    "拉血": "便血",
    "长痘痘": "痤疮",
    "长痘": "痤疮",
    "冒痘": "痤疮",
    "大姨妈痛": "痛经",
    "姨妈痛": "痛经",
    "脚崴了": "扭伤",
    "崴脚": "扭伤",
    "干眼症": "眼干",
    "眼睛干涩": "眼干",
    "阿莫西林": "阿莫西林胶囊",
    "布洛芬": "布洛芬缓释胶囊",
    "对乙酰氨基酚": "对乙酰氨基酚片",
}


class EntityExtractor:
    """将 4 万+ 实体构建为内存前缀树，单次扫描 O(len(text)) 提取问题中的实体及类型。"""

    def __init__(self, vocab: Optional[Dict[str, Set[str]]] = None):
        self._trie: Dict[str, dict] = {}
        self.vocab_size = 0
        if vocab:
            self.build(vocab)

    def build(self, vocab: Dict[str, Set[str]]) -> None:
        self._trie = {}
        total = 0
        for label, words in vocab.items():
            for word in words:
                w = word.strip()
                if len(w) < 2:  # 过滤单字实体，避免“痛/药/肺”等引起大量误匹配
                    continue
                node = self._trie
                for ch in w:
                    node = node.setdefault(ch, {})
                labels_set: Set[str] = node.setdefault("__labels__", set())  # 同一词可能同时属于多个标签（如疾病+症状）
                labels_set.add(label)
                total += 1
        self.vocab_size = total
        logger.info("实体前缀树构建完成，共加载 %d 个实体词条", total)

    @classmethod
    def from_port_or_file(
        cls, graph_port: Optional[GraphStorePort], medical_json_path: str
    ) -> "EntityExtractor":
        extractor = cls()
        if graph_port is not None:
            try:
                vocab = graph_port.load_entity_vocab()
                if sum(len(v) for v in vocab.values()) > 0:
                    extractor.build(vocab)
                    return extractor
            except Exception as exc:
                logger.warning("从图存储加载实体词典失败，尝试从 JSON 文件降级加载: %s", type(exc).__name__)
        path = Path(medical_json_path)
        if path.exists():
            vocab = _load_vocab_from_json(path)
            extractor.build(vocab)
        return extractor

    def extract(self, question: str) -> Dict[str, List[str]]:
        """返回 {实体名: [标签列表]}，先做口语同义词归一化，再过滤被更长实体包含的短子串。"""
        if not question or not self._trie:
            return {}

        normalized = question
        for slang, standard in COLLOQUIAL_SYNONYMS.items():  # 口语同义词归一化（如“拉肚子”->“腹泻”，且防重复拼写）
            if slang in normalized and standard not in normalized:
                normalized = normalized.replace(slang, standard)

        raw_matches: List[Tuple[int, int, str, List[str]]] = []
        n = len(normalized)
        for i in range(n):  # 从每个起始位置沿前缀树向后最长匹配
            node = self._trie
            for j in range(i, n):
                ch = normalized[j]
                if ch not in node:
                    break
                node = node[ch]
                if "__labels__" in node:
                    raw_matches.append((i, j + 1, normalized[i : j + 1], sorted(node["__labels__"])))

        filtered: Dict[str, List[str]] = {}
        for start, end, word, labels in sorted(raw_matches, key=lambda x: -(x[1] - x[0])):  # 最长优先去重：剔除被更长实体包含的子串（如“肺炎”盖掉“炎”）
            is_sub = any(
                (o_start <= start and o_end >= end and (o_end - o_start) > (end - start))
                for o_start, o_end, _, _ in raw_matches
            )
            if not is_sub:
                filtered[word] = labels
        return filtered


def _load_vocab_from_json(path: Path) -> Dict[str, Set[str]]:
    vocab: Dict[str, Set[str]] = {label: set() for label in ENTITY_LABELS}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("name"):
                vocab["Disease"].add(str(item["name"]).strip())
            for s in item.get("symptom") or []:
                vocab["Symptom"].add(str(s).strip())
            for d in (item.get("common_drug") or []) + (item.get("recommand_drug") or []):
                vocab["Drug"].add(str(d).strip())
            for fd in (item.get("do_eat") or []) + (item.get("not_eat") or []) + (item.get("recommand_eat") or []):
                vocab["Food"].add(str(fd).strip())
            for ck in item.get("check") or []:
                vocab["Check"].add(str(ck).strip())
            for dep in item.get("cure_department") or []:
                vocab["Department"].add(str(dep).strip())
            for ac in item.get("acompany") or []:
                vocab["Disease"].add(str(ac).strip())
    return vocab
