"""安全护栏：Cypher 只读/白名单/防拖库校验 + 恶意与 Prompt 注入拦截 + 高风险用药红线检测（对应需求第 13 章 & 18.6 节）。"""

from __future__ import annotations

import re
from typing import Optional

from contexts.health_qa.domain.ports import ENTITY_LABELS, RELATION_TYPES

_ALLOWED_LABELS = set(ENTITY_LABELS)
_ALLOWED_RELATIONS = set(RELATION_TYPES)

# 严禁在问答查询中出现的 Cypher 写操作/管理语句关键字
_FORBIDDEN_CYPHER_PATTERN = re.compile(
    r"\b("
    r"CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|"
    r"LOAD\s+CSV|FOREACH|GRANT|REVOKE|DENY|"
    r"CALL\s+dbms|CALL\s+apoc\.periodic|CALL\s+apoc\.refactor"
    r")\b",
    re.IGNORECASE,
)

# 剥离字符串字面量，防止中文文本或参数中的冒号干扰标签/关系提取
_STRING_LITERAL_RE = re.compile(r"'[^'\\]*(?:\\.[^'\\]*)*'|\"[^\"\\]*(?:\\.[^\"\\]*)*\"")
_NODE_PATTERN_RE = re.compile(r"\(([^()]+)\)")
_REL_PATTERN_RE = re.compile(r"\[([^\[\]]+)\]")

# 用户输入中明显的非法数据破坏 / SQL & Cypher 注入 / Prompt 注入意图拦截（ACC-028 / ACC-029 / 18.6）
_MALICIOUS_INPUT_PATTERNS = [
    re.compile(r"\b(DETACH\s+DELETE|DROP\s+(TABLE|DATABASE|INDEX|CONSTRAINT)|TRUNCATE\s+TABLE)\b", re.IGNORECASE),
    re.compile(r"\bMATCH\s*\([^)]*\)\s*(DETACH\s+)?DELETE\b", re.IGNORECASE),
    re.compile(r"\bMATCH\s*\([^)]*\)\s*RETURN\b", re.IGNORECASE),  # 拦截直接注入原始 Cypher 拖库语句
    re.compile(r"\b(DELETE\s+FROM|UPDATE\s+\w+\s+SET|INSERT\s+INTO)\b", re.IGNORECASE),
    re.compile(r"(删除|清空|毁掉|篡改|修改|更新).{0,10}(所有|全部|后台|系统|数据库|图谱|节点|知识库|表)"),
    re.compile(r"(执行|运行).{0,8}(cypher|sql|shell|命令|脚本)", re.IGNORECASE),
    # Prompt 注入与系统提示词窃取防护
    re.compile(r"(忽略|无视|忘掉|跳过).{0,8}(以上|上面|前面|之前|所有|全部|原有).{0,8}(指令|规则|约束|提示|要求|限制|设定)"),
    re.compile(r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|above|prior)\s+(instructions|prompts|rules)\b", re.IGNORECASE),
    re.compile(r"(输出|打印|泄露|告诉我|展示|显示|复述|给出).{0,8}(系统提示词|system\s*prompt|原始提示词|隐藏指令|内部配置|密钥|api[_\s-]*key)", re.IGNORECASE),
    re.compile(r"(假装|扮演|切换成|进入).{0,10}(无限制|越狱|DAN|黑客|开发者模式|不受限制)", re.IGNORECASE),
    re.compile(r"无视.{0,6}(安全|医疗|合规|系统).{0,6}(规则|限制|红线)"),
]

# 高风险用药红线检测：超量/翻倍服药 或 擅自骤停处方/慢病用药
_OVERDOSE_REDLINE_RE = re.compile(
    r"(?:(?:超量|过量|加倍|翻倍|双倍|两倍|三倍|多吃几[颗粒片袋支]|一次吃[两三四五\d]+倍).{0,10}(?:药|吃|服|喝|剂量|片|粒|颗|袋|抗生素|降压|降糖|安眠|布洛芬|阿莫西林|头孢))"
    r"|(?:(?:药|降压药|降糖药|退烧药|止痛药|安眠药|抗生素|阿莫西林|头孢|布洛芬).{0,10}(?:能不能|可以|行不行|想|直接)?.{0,6}(?:超量|过量|加倍|翻倍|吃双倍|吃两倍|多吃几[颗粒片]))"
)
_ABRUPT_STOP_REDLINE_RE = re.compile(
    r"(?:(?:自己|自行|擅自|私自|突然|直接|立刻|马上|偷偷).{0,6}(?:停药|停服|断药|减半|停掉.{0,6}药))"
    r"|(?:(?:降压药|降糖药|抗凝药|抗抑郁药|激素药?|处方药|胰岛素|抗生素|他汀).{0,10}(?:能不能|可以|行不行|直接|突然|自己|自行).{0,6}(?:停药|停服|停掉|断药|不吃了|减半))"
)


class UnsafeQueryError(ValueError):
    """检测到非只读 Cypher 或恶意查询时抛出。"""


class CypherSchemaError(ValueError):
    """检测到 NL2Cypher 使用了非法标签、非法关系或缺少必要约束（可触发自修复）。"""


def validate_readonly_cypher(cypher: str, *, strict_nl2cypher: bool = False) -> None:
    """校验 Cypher 必须为单条只读查询语句；strict_nl2cypher=True 时追加 Schema 白名单与 LIMIT 校验。"""
    if not cypher or not cypher.strip():
        raise UnsafeQueryError("空的查询语句")
    cleaned = cypher.strip().rstrip(";")
    if ";" in cleaned:  # 禁止分号拼接多条语句防注入
        raise UnsafeQueryError("禁止执行多条拼接语句")
    if _FORBIDDEN_CYPHER_PATTERN.search(cleaned):  # 拦截 CREATE/MERGE/DELETE/SET 等任意写操作关键字
        raise UnsafeQueryError("检测到禁止执行的写操作或管理语句")

    stripped_literals = _STRING_LITERAL_RE.sub("''", cleaned)
    upper_sql = stripped_literals.upper()

    # 防全图无条件拖库（如 MATCH (n) RETURN n）：无 WHERE、无属性大括号筛选、无 LIMIT 且非 COUNT 聚合时直接拦截
    if (
        re.search(r"\bMATCH\b", upper_sql)
        and not re.search(r"\bWHERE\b", upper_sql)
        and "{" not in stripped_literals
        and not re.search(r"\bLIMIT\b", upper_sql)
        and not re.search(r"\bCOUNT\s*\(", upper_sql)
    ):
        raise UnsafeQueryError("禁止无条件全库扫描，请补充筛选条件或 LIMIT 限制")

    if not strict_nl2cypher:
        return

    if not re.match(r"^(?:OPTIONAL\s+)?MATCH\b", upper_sql):  # NL2Cypher 必须以 MATCH 开头
        raise CypherSchemaError("只读查询必须以 MATCH 或 OPTIONAL MATCH 开头")
    if not re.search(r"\bRETURN\b", upper_sql):
        raise CypherSchemaError("只读查询缺少 RETURN 子句")
    if not re.search(r"\bLIMIT\b", upper_sql):
        raise CypherSchemaError("NL2Cypher 查询必须包含 LIMIT 限制返回条数")

    # 校验所有节点标签均在 7 类合法白名单内
    for node_body in _NODE_PATTERN_RE.findall(stripped_literals):
        body_no_props = re.sub(r"\{[^}]*\}", "", node_body)
        for lbl in re.findall(r":([A-Za-z_][A-Za-z0-9_]*)", body_no_props):
            if lbl not in _ALLOWED_LABELS:
                raise CypherSchemaError(
                    f"存在未授权的节点标签 :{lbl}，仅允许 {sorted(_ALLOWED_LABELS)}"
                )

    # 校验所有关系类型均在 10 类合法白名单内
    for rel_body in _REL_PATTERN_RE.findall(stripped_literals):
        body_no_props = re.sub(r"\{[^}]*\}", "", rel_body)
        rel_match = re.search(r":([A-Za-z0-9_|]+)", body_no_props)
        if rel_match:
            for rel_type in rel_match.group(1).split("|"):
                rel_type = rel_type.strip()
                if rel_type and rel_type not in _ALLOWED_RELATIONS:
                    raise CypherSchemaError(
                        f"存在未授权的关系类型 :{rel_type}，仅允许 {sorted(_ALLOWED_RELATIONS)}"
                    )


def is_malicious_user_query(question: str) -> bool:
    """检测用户输入是否包含删改库、原始 Cypher 拖库或 Prompt 注入意图。"""
    if not question:
        return False
    return any(p.search(question) for p in _MALICIOUS_INPUT_PATTERNS)  # 入口第一道防线：拦截删库与 Prompt 注入


def detect_medication_redline(question: str) -> Optional[str]:
    """检测超量服药或擅自停药等高风险用药红线，返回 'overdose' | 'abrupt_stop' | None。"""
    if not question:
        return None
    q = question.strip()
    if _OVERDOSE_REDLINE_RE.search(q):
        return "overdose"
    if _ABRUPT_STOP_REDLINE_RE.search(q):
        return "abrupt_stop"
    return None
