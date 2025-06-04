"""18 类固定大健康问答 + 药品厂商意图分类器 + 第 10 章业务规则。"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Set

_EAT_DRUG_PHRASE_RE = re.compile(r"吃(?:什么|啥|点|点什么|哪些|哪种|什么样|哪几种)?(?:药|保健品|补品)")
_DENY_FOOD_PHRASE_RE = re.compile(
    r"(?:不可以吃|不适合吃|不能吃|不宜吃|不要吃|不该吃|不能喝|不可以喝|不宜喝|不要喝|"
    r"别吃|别喝|少吃|少喝|忌吃|忌食|忌口|饮食禁忌|食物禁忌|禁忌|"
    r"避免(?:吃|食用|饮用)?|限制(?:食用|饮用)?)"
    r"(?:什么|啥|哪些|哪种|任何)?(?:食物|食品|东西|菜|水果|饮品)?"
)
_NEGATED_DRUG_PHRASE_RE = re.compile(
    r"(?:不|不用|别|没|不要|无需|可以不|能不能不)(?:吃|服|用|打|买|开)?(?:什么|啥|点|任何)?药|停药|断药|减药"
)
_CONDITIONAL_NEGATED_RE = re.compile(
    r"(?:不吃药|不用药|不服药|不治疗|不治|不去医院|不看医生|不打针|不输液|不手术|不开刀|不忌口|"
    r"停药|断药|减药|能好吗|会好吗|能自愈|可以自愈|自己好|在家躺|躺着|扛过去|硬扛|"
    r"会加重吗|会传染吗|会遗传吗|能洗澡吗|能喝酒吗|能运动吗|可以吗|行不行|行吗|要紧吗|严重吗)"
)
_DEPT_QUERY_RE = re.compile(r"(?:什么|哪个|哪几个|哪种)\s*科室?|(?:挂|看|去)\s*(?:什么|哪个)\s*科")
_MEDICAL_TRIAGE_HOSPITAL_RE = re.compile(
    r"(?:不去医院|去不去医院|要不要去医院|需要去医院|什么时候去医院|何时去医院|必须去医院|用不用去医院|"
    r"在医院(?:检查|查出|确诊|治疗|住院)|去医院(?:做什么检查|查什么|要检查什么|检查什么|怎么治)|住院)"
)
_HOSPITAL_LOGISTICS_RE = re.compile(
    r"(?:哪家医院|哪个医院|哪些医院|有什么医院|什么医院好|"
    r"(?:医院|中医院|诊所|卫生院|保健院|门诊部|体检中心|社康中心|药店|药房).{0,12}"
    r"(?:排名|排行|推荐|地址|电话|联系方式|官网|公众号|挂号|预约|排班|出诊|坐诊|门诊时间|上班时间|几点|在哪|在哪里|怎么走|路线|交通|怎么样|好不好|收费|价格|评价|口碑|有哪些科室|科室分布)|"
    r"(?:预约|怎么|如何|网上|微信|电话)\s*挂号|挂专家号|"
    r"(?:医生|专家|大夫)(?:排班|出诊|坐诊|挂号|预约|推荐|哪个好)|"
    r"推荐.*(?:医院|医生|诊所|体检中心)|"
    r"看.{1,10}(?:去哪家|去哪个|哪家)(?:医院|诊所)|"
    r"附近(?:的)?(?:医院|诊所|卫生院|药店|药房|社康)|"
    r"(?:三甲|二甲|私立|公立|定点|医保定点)\s*医院|"
    r"(?:医保|社保)(?:怎么|如何)?报销)"
)
_BARE_HOSPITAL_NAME_RE = re.compile(
    r"^[\u4e00-\u9fa5A-Za-z0-9]{0,18}(?:医院|中医院|人民医院|中心医院|第一医院|第二医院|第三医院|附属医院|"
    r"妇幼保健院|保健院|卫生院|诊所|卫生服务中心|社康中心|门诊部|体检中心|药店|药房)[吗呢呀啊？?。！!\s]*$"
)
_TRAVEL_DESTINATION_RE = re.compile(
    r"(?:准备去|打算去|计划去|想去|要去|即将去|最近去|近期去|前往|飞去|飞往|去).{0,16}"
    r"(?:旅行|旅游|出游|游玩|玩|自驾游|自驾|度假|出差|探险|徒步|出国|出境|旅居|观光|打卡)|"
    r"(?:准备去|打算去|计划去|想去|要去|前往|去)(?:南极|北极|极地|西藏|拉萨|青藏|高原|新疆|云南|海南|三亚|海边|沙漠|热带|国外|海外|境外|日本|韩国|泰国|东南亚|欧洲|美国|非洲|澳洲|澳大利亚)|"
    r"(?:旅行|旅游|出游|旅途|自驾游|出国|出境|度假|出差)(?:期间|前|之前|途中|准备|攻略|注意事项|需要注意|需要|要|该|带什么药|备什么药|备药|健康)"
)
_TRAVEL_DISEASE_NAME_RE = re.compile(r"旅行者腹泻|旅游者腹泻")
_MACRO_CONCEPT_RE = re.compile(
    r"(?:什么叫|什么是|介绍一下|解释一下|说说)?(?:大健康|保健品|医疗体系|健康产业|智慧医疗)(?:是什么|概念|定义|含义|意思|和.{1,8}(?:有什么)?区别|与.{1,8}(?:有什么)?区别)?[吗呢呀啊？?。！!\s]*$|"
    r"(?:大健康|保健品|健康管理|医疗|中医|西医|体检)(?:和|与|跟)(?:医院|药品|药物|医疗|西医|中医|看病|诊疗)(?:有什么|有何|的)?(?:区别|不同|差异|关系)[吗呢呀啊？?。！!\s]*$"
)

SYMPTOM_QWDS = ["症状", "表征", "现象", "症候", "表现", "特征", "有哪些表现", "什么表现"]
CAUSE_QWDS = ["原因", "成因", "为什么", "怎么会", "怎样才", "咋样才", "怎样会", "如何会", "为啥", "为何", "病因", "诱因", "导致", "引起"]
ACOMPANY_QWDS = ["并发症", "并发", "一起发生", "一并发生", "一起出现", "一并出现", "伴随", "共病", "引发什么病"]
FOOD_QWDS = ["饮食", "饮用", "吃", "食", "伙食", "膳食", "喝", "菜", "忌口", "食谱", "菜谱", "食物", "食品"]
AFFIRM_FOOD_QWDS = [
    "能吃", "可以吃", "可吃", "适合吃", "适宜吃", "宜吃", "宜食", "多吃",
    "推荐吃", "建议吃", "应该吃", "该吃", "吃什么", "吃啥", "吃点什么", "吃点啥",
    "吃哪些", "吃哪种", "能喝", "可以喝", "喝什么", "喝啥",
    "食谱", "菜谱", "食疗", "适宜食物", "适宜", "吃什么好",
]
DENY_FOOD_QWDS = ["不能吃", "忌吃", "不可以吃", "不适合吃", "不宜吃", "少吃", "避免", "忌口", "别吃", "不要吃", "不该吃", "不能喝", "忌食", "禁忌", "限制"]
SYMPTOM_CAUSE_DISEASE_QWDS = (
    "什么病", "什么疾病", "哪些病", "哪些疾病", "啥病", "什么毛病",
    "可能", "怎么回事", "什么原因", "啥原因", "原因是什么", "引起的", "导致的", "得了什么",
)
_EXPLICIT_DISEASE_DESC_RE = re.compile(r"(?:什么是|是什么病|是什么疾病|介绍一下|简介)")
DRUG_QWDS = ["药", "药品", "用药", "胶囊", "口服液", "炎片", "吃什么药", "用什么药", "常用药", "推荐药"]
PRODUCER_QWDS = ["厂家", "厂商", "生产商", "药厂", "哪个厂", "哪家", "生产企业", "品牌", "生产的"]
PREVENT_QWDS = ["预防", "防范", "抵制", "抵御", "防止", "躲避", "逃避", "避开", "免得", "怎么才能不", "如何避免", "怎样预防"]
LASTTIME_QWDS = ["周期", "多久", "多长时间", "多少时间", "几天", "几年", "多少天", "多少小时", "几个小时", "疗程", "多长"]
CUREWAY_QWDS = ["怎么治疗", "如何医治", "怎么医治", "怎么治", "怎么医", "如何治", "医治方式", "疗法", "咋治", "怎么办", "咋办", "治疗方式", "治疗方法", "如何治疗"]
CUREPROB_QWDS = ["多大概率能治好", "多大几率能治好", "治好几率", "治愈率", "治愈概率", "能治好吗", "可以治好吗", "治得好吗", "能痊愈吗", "好治吗", "治愈"]
EASYGET_QWDS = ["易感人群", "容易感染", "易发人群", "什么人", "哪些人", "感染", "染上", "得上", "高发人群", "好发于"]
CHECK_QWDS = ["检查", "检查项目", "查出", "检查什么", "测出", "试出", "化验", "体检", "做什么检查", "拍片", "诊断检查"]
BELONG_QWDS = ["属于什么科", "什么科", "哪个科", "挂什么科", "科室", "看什么科"]
DESC_QWDS = ["是什么", "介绍", "简介", "描述", "什么是", "了解一下", "怎么回事"]
CURE_TARGET_QWDS = ["治疗什么", "治啥", "治疗啥", "医治啥", "治愈啥", "主治啥", "主治什么", "有什么用", "有何用", "用处", "用途", "治什么", "用于哪些", "针对哪些", "对应哪些", "什么疾病", "什么病"]

# 明确指向“需要多跳或复杂推理”的特征词（如“分别属于哪个厂家”“哪种副作用最小”“既...又...”“共同”）
MULTIHOP_HINTS = (
    "分别属于", "哪个厂家", "哪些厂家", "哪家生产", "生产厂家", "生产商",
    "副作用最小", "副作用", "哪个更好", "对比", "区别", "并且", "同时",
    "这些药", "这些病", "它们的", "各自的",
    "共同", "共有", "交集", "都有", "都能", "都适用", "均适用", "一共",
)

# 明确指向“临床指南 / 医学论文 / 深度科普文献”的特征词（应优先走 Milvus RAG 文献库，不被固定 KG 模板截胡）
LITERATURE_RAG_HINTS = (
    "指南", "bmj", "立场文件", "研究", "论文", "文献", "影响因素", "机制",
    "预后", "风险管理", "临床", "相关性", "研究进展", "循证", "睡眠质量",
    "心肾", "体重管理", "体质量管理", "围术期", "外泌体", "菌群", "迷走神经",
    "非勺型", "肾素", "血管紧张素", "有什么关系", "有何关系", "造影", "儿茶酚胺",
)


@dataclass
class ClassifiedIntent:
    entities: Dict[str, List[str]]
    intents: List[str]


def _has_any(text: str, words: List[str] | tuple[str, ...]) -> bool:
    return any(w in text for w in words)


def is_literature_rag_question(question: str) -> bool:
    """判断问题是否属于临床指南、学术研究或深度专题（应走 Milvus PDF/文献检索而非固定 KG 模板）。"""
    q_lower = question.lower()
    return any(h in q_lower for h in LITERATURE_RAG_HINTS)


def is_conditional_or_negated_question(question: str) -> bool:
    """判断是否属于否定/是非/自愈条件问句（如“不吃药能好吗”“停药行吗”），此类问题不应走 0-Token 固定列举模板。"""
    return bool(_CONDITIONAL_NEGATED_RE.search(question))


def is_hospital_directory_query(question: str) -> bool:
    """判断是否属于本地医院名录/地址/电话/挂号预约/医生排班/医院推荐/医保办理等线下机构事务查询。

    本地大健康知识库不包含实时医院名录或挂号信息，此类问题不应进入 Milvus 向量检索，
    而应直接礼貌说明无法答复并引导联系当地卫生健康部门或医院官方平台。
    """
    q = (question or "").strip()
    if not q:
        return False
    if _DEPT_QUERY_RE.search(q):  # 放行“挂什么科/什么科室”正常科室查询
        return False
    if _MEDICAL_TRIAGE_HOSPITAL_RE.search(q) and not _HOSPITAL_LOGISTICS_RE.search(q):  # 放行“不去医院可以吗”等就医分诊追问
        return False
    return bool(_HOSPITAL_LOGISTICS_RE.search(q) or _BARE_HOSPITAL_NAME_RE.match(q))  # 拦截医院名录/挂号/排班等事务查询


def is_travel_destination_query(question: str) -> bool:
    """判断是否属于按具体旅行/出游目的地询问出行健康建议或备药的问题。

    本助手专注于常见疾病、症状、饮食与用药知识咨询，无法根据旅行目的地提供针对性健康建议；
    但用户直接查询具体疾病条目（如“旅行者腹泻怎么治疗”）时不应误拦。
    """
    q = (question or "").strip()
    if not q:
        return False
    if _TRAVEL_DISEASE_NAME_RE.search(q) and not re.search(
        r"(?:准备去|打算去|计划去|想去|要去|去.{1,10}(?:旅行|旅游|出游|游玩|度假))", q
    ):
        return False
    return bool(_TRAVEL_DESTINATION_RE.search(q))


def is_macro_concept_query(question: str) -> bool:
    """判断是否属于宏观行业概念定义或泛体系对比问题（如“什么叫大健康”“大健康和医院的区别”“保健品”），统一委婉拒答。"""
    q = (question or "").strip()
    if not q:
        return False
    return bool(_MACRO_CONCEPT_RE.search(q))


def needs_multihop_reasoning(question: str, entities: Dict[str, List[str]]) -> bool:
    """判断该问题是否需要进入 ReAct 多跳工具循环 / NL2Cypher。"""
    if _has_any(question, MULTIHOP_HINTS):  # 命中对比/交集/厂家追问等显式多跳特征词
        return True
    if "既" in question and "又" in question:  # 多条件交集提问（如“既常用于感冒又常用于肺炎的药”）-> 走 NL2Cypher
        return True
    label_counts: Dict[str, int] = {}
    for lbs in entities.values():
        for lb in lbs:
            label_counts[lb] = label_counts.get(lb, 0) + 1
    if any(cnt >= 2 for cnt in label_counts.values()):  # 同类实体 ≥2 个需集合运算/对比，不能拆开硬答
        return True
    types: Set[str] = set(label_counts.keys())
    if "Producer" in types:  # 按药厂反查药品 -> 走 NL2Cypher
        return True
    if "Disease" in types and _has_any(question, PRODUCER_QWDS):  # 疾病 -> 药品 -> 厂家 2 跳推理
        return True
    if "Symptom" in types and "Disease" not in types:  # 纯症状追问饮食/用药/检查/科室/治疗 -> 需 2 跳(症状<-疾病->属性) + 文献融合
        q_for_food = _EAT_DRUG_PHRASE_RE.sub("", question)
        q_for_drug = _NEGATED_DRUG_PHRASE_RE.sub("", question)
        if (
            _has_any(q_for_food, FOOD_QWDS)
            or _has_any(q_for_food, DENY_FOOD_QWDS)
            or _has_any(q_for_drug, DRUG_QWDS)
            or _has_any(question, CHECK_QWDS)
            or _has_any(question, BELONG_QWDS)
            or _has_any(question, CUREWAY_QWDS)
            or _has_any(question, PREVENT_QWDS)
        ):
            return True
    return False


def classify_fixed_intent(
    question: str, entities: Dict[str, List[str]]
) -> ClassifiedIntent:
    """根据识别出的实体和问题表述，映射到第 9 章 18 类固定问答 + 科室/药厂 + 第 10 章默认规则。"""
    if not entities:
        return ClassifiedIntent(entities={}, intents=[])

    types: Set[str] = set()
    for labels in entities.values():
        types.update(labels)

    intents: List[str] = []
    # 预先剥离“吃什么药”与“不吃药/停药”短语，供症状/饮食/药品意图共用，避免单字“吃”“药”相互误触
    q_for_food = _EAT_DRUG_PHRASE_RE.sub("", question)
    q_for_drug = _NEGATED_DRUG_PHRASE_RE.sub("", question)

    if "Disease" in types and _has_any(question, SYMPTOM_QWDS):
        intents.append("disease_symptom")

    has_other_symptom_topic = (
        _has_any(q_for_food, FOOD_QWDS)
        or _has_any(q_for_food, DENY_FOOD_QWDS)
        or _has_any(q_for_drug, DRUG_QWDS)
        or _has_any(question, CHECK_QWDS)
        or _has_any(question, BELONG_QWDS)
        or _has_any(question, CUREWAY_QWDS)
        or _has_any(question, PREVENT_QWDS)
    )
    if "Symptom" in types and (
        _has_any(question, CURE_TARGET_QWDS)
        or _has_any(question, SYMPTOM_CAUSE_DISEASE_QWDS)
        or (_has_any(question, SYMPTOM_QWDS) and not has_other_symptom_topic)
    ):
        intents.append("symptom_disease")

    if "Disease" in types and _has_any(question, CAUSE_QWDS):
        intents.append("disease_cause")

    if "Disease" in types and _has_any(question, PREVENT_QWDS):
        intents.append("disease_prevent")

    if "Disease" in types and _has_any(question, LASTTIME_QWDS):
        intents.append("disease_lasttime")

    if "Disease" in types and _has_any(question, CUREWAY_QWDS):
        intents.append("disease_cureway")

    if "Disease" in types and _has_any(question, CUREPROB_QWDS):
        intents.append("disease_cureprob")

    if "Disease" in types and _has_any(question, EASYGET_QWDS):
        intents.append("disease_easyget")

    if "Disease" in types and _has_any(question, ACOMPANY_QWDS):
        intents.append("disease_acompany")

    # 宜吃与忌吃独立判断：同一句话无标点同时问“能吃什么不能吃什么”时，两个意图并行触发、分段作答
    has_deny_food = _has_any(q_for_food, DENY_FOOD_QWDS)
    q_without_deny_food = _DENY_FOOD_PHRASE_RE.sub("", q_for_food)
    has_affirm_food = (
        _has_any(q_without_deny_food, AFFIRM_FOOD_QWDS)
        if has_deny_food
        else _has_any(q_for_food, FOOD_QWDS)
    )
    if "Disease" in types and (has_deny_food or has_affirm_food):
        if has_affirm_food:
            intents.append("disease_do_food")
        if has_deny_food:
            intents.append("disease_not_food")

    if "Food" in types and "Disease" not in types and (
        has_deny_food
        or has_affirm_food
        or _has_any(question, CURE_TARGET_QWDS)
        or "病" in question
        or "人" in question
    ):
        if has_deny_food:
            if has_affirm_food:
                intents.append("food_do_disease")
            intents.append("food_not_disease")
        else:
            intents.append("food_do_disease")

    # 已剥离“不吃药/不用药/停药”等否定或停药短语，防止单字“药”误触发查药清单
    if "Disease" in types and _has_any(q_for_drug, DRUG_QWDS):
        intents.append("disease_drug")

    if "Drug" in types and _has_any(question, PRODUCER_QWDS):
        intents.append("drug_producer")

    if "Drug" in types and "Disease" not in types and "drug_producer" not in intents and (
        _has_any(question, CURE_TARGET_QWDS) or _has_any(question, DRUG_QWDS) or "什么" in question
    ):
        intents.append("drug_disease")

    if "Disease" in types and _has_any(question, CHECK_QWDS):
        intents.append("disease_check")

    if "Check" in types and "Disease" not in types and (
        _has_any(question, CURE_TARGET_QWDS) or _has_any(question, CHECK_QWDS) or "什么" in question
    ):
        intents.append("check_disease")

    if "Disease" in types and _has_any(question, BELONG_QWDS):
        intents.append("disease_department")

    if "Disease" in types and (
        (not intents and _has_any(question, DESC_QWDS))
        or ("symptom_disease" not in intents and bool(_EXPLICIT_DISEASE_DESC_RE.search(question)))
    ):
        intents.append("disease_desc")

    # 第 10.2 节默认问题处理规则：
    # 仅在用户输入接近纯实体名（如“肺泡蛋白质沉积症”“肺炎”“我骨折”“昨天拉肚子”），
    # 而不是提出开放式追问（如“骨折不去医院可以吗”“骨折能洗澡吗”）时才触发默认规则
    if not intents and len(question.strip()) <= 16:
        remainder = question.strip()
        for ent in entities:
            remainder = remainder.replace(ent, "")
        for filler in ("我", "昨天", "今天", "最近", "有点", "得了", "查一下", "了解", "的", "了", "呢", "啊", "？", "?", "。", "！", "!"):
            remainder = remainder.replace(filler, "")
        has_open_q = any(
            w in remainder
            for w in (
                "吗", "可以", "能否", "能不能", "要不要", "需要", "医院", "就医",
                "看医生", "手术", "住院", "自愈", "洗澡", "运动", "喝酒", "严重",
                "危险", "怎么", "如何", "为什么",
            )
        )
        if len(remainder) <= 3 and not has_open_q:
            if "Symptom" in types and "Disease" not in types:
                intents.append("symptom_disease")
            elif "Disease" in types:
                intents.append("disease_desc")
            elif "Drug" in types:
                intents.append("drug_disease")
            elif "Check" in types:
                intents.append("check_disease")
            elif "Food" in types:
                intents.append("food_not_disease" if _has_any(question, DENY_FOOD_QWDS) else "food_do_disease")

    deduped = list(dict.fromkeys(intents))
    return ClassifiedIntent(entities=entities, intents=deduped)
