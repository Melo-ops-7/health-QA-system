"""独立事实可靠性核验护栏（FR-023 + 12.5 核验失败不阻断 + 严格净除发散/非本地片段 + unsupported 硬拦截）。"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List

from contexts.health_qa.domain.ports import LLMPort
from contexts.health_qa.domain.prompts import RELIABILITY_CHECK_PROMPT
from core.logging import logger
from schemas.qa import HEALTH_DISCLAIMER

_PURE_CITATION_TAG_RE = re.compile(r"^[【\[（(]?\s*来源[：:][^】\]）)]*[】\]）)]?$")
_INLINE_CITATION_RE = re.compile(r"[【\[（(]\s*来源[：:][^】\]）)]*[】\]）)]")
_STRUCTURAL_LEADIN_RE = re.compile(
    r"^.{0,32}(?:主要包括以下几类|包括以下几类|主要有以下几类|常见如下|主要包括|如下|以下几项|以下几个方面|以下参考)[：:]\s*$"
)
# 仅允许急症场景下的极简“尽快就诊 / 立即拨打 120”提示，禁止展开具体急救操作或通用科普
_EMERGENCY_REDIRECT_RE = re.compile(
    r"(?:120|急救电话|心理援助热线|12320|400-161-9995|尽快前往医院|立即前往医院|立刻前往医院|及时前往医院|尽快就医|尽快就诊|立即就医|立刻就医|急诊就诊)"
)
_PROCEDURAL_OR_GENERAL_RE = re.compile(
    r"(?:侧卧|侧躺|平躺|头偏|塞|撬|按压|捆绑|掰直|掐人中|喂水|喂药|衣领|腰带|垫软|硬物|尖锐物|记录时间|脑电图|影像|"
    r"复查|多喝|作息|饮食|辛辣|规律|通风|洗手|手部卫生|通用安全提醒|通用提醒|温馨提示|保护头部|移开危险物|清理口鼻|保持呼吸道)"
)
_GENERIC_REMINDER_HEADING_RE = re.compile(
    r"^\s*(?:#{1,3}\s*|\*\*)?(?:通用安全提醒|通用提醒|安全提醒|温馨提示)(?:\*\*)?[：:]?\s*$"
)
_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:#{1,3}\s+.+|(?:\*\*)?[一二三四五六七八九十]+[、.．]\s*[^。！？]{1,28}(?:\*\*)?)\s*$"
)
_BULLET_PREFIX_RE = re.compile(r"^(\s*(?:[-*•]|\d+\.)\s*)")
_EMPTY_SUBLABEL_RE = re.compile(
    r"(?:^|(?<=[；;]))\s*(?:\*\*[^*\n]{1,18}\*\*|[\u4e00-\u9fffA-Za-z0-9（）()]{1,14})[：:]\s*(?=[；;。]|$)"
)


def _is_non_substantive_snippet(snippet: str) -> bool:
    """过滤纯来源标签与不含实质医学断言的排版过渡句。"""
    s = snippet.strip()
    if not s or _PURE_CITATION_TAG_RE.match(s):
        return True
    no_cite = _INLINE_CITATION_RE.sub("", s).strip()
    if len(no_cite) < 4:
        return True
    if _STRUCTURAL_LEADIN_RE.match(no_cite):
        return True
    return False


def _is_brief_emergency_redirect(snippet: str) -> bool:
    """识别急症场景下允许保留的极简单句“请立即拨打 120 / 请尽快就诊”提示（不含具体急救操作步骤）。"""
    plain = re.sub(r"\*\*", "", _INLINE_CITATION_RE.sub("", snippet or "")).strip()
    if not plain or len(plain) > 55:
        return False
    if _PROCEDURAL_OR_GENERAL_RE.search(plain):
        return False
    return bool(_EMERGENCY_REDIRECT_RE.search(plain))


def _strip_generic_reminder_section(text: str) -> str:
    """移除模型擅自追加的“通用安全提醒 / 通用提醒 / 温馨提示”独立板块。"""
    if not text:
        return text
    lines = text.replace("\r\n", "\n").split("\n")
    out: List[str] = []
    skipping = False
    for line in lines:
        if _GENERIC_REMINDER_HEADING_RE.match(line):
            skipping = True
            continue
        if skipping:
            # 遇到下一个正常章节标题时停止跳过；否则继续跳过该通用提醒板块的正文
            if _SECTION_HEADING_RE.match(line) and not _GENERIC_REMINDER_HEADING_RE.match(line):
                skipping = False
                out.append(line)
            continue
        out.append(line)
    merged = "\n".join(out)
    merged = re.sub(r"\n{3,}", "\n\n", merged).strip()
    return merged


def _cleanup_modified_line(line: str) -> str:
    """删除非本地片段后，清理空 Markdown 加粗符(****)、残留顿号、空子标签与多余分号，保持排版自然。"""
    m = _BULLET_PREFIX_RE.match(line)
    prefix = m.group(1) if m else ""
    body = line[len(prefix) :]

    # 0. 先清除因删除加粗内部文字而残留的空加粗符号（如 **** / ** **）
    body = re.sub(r"\*\*\s*\*\*", "", body)

    # 1. 清理相邻或悬空的顿号/逗号
    body = re.sub(r"[、，,]\s*[、，,]+", "、", body)
    body = re.sub(r"[、，,]+\s*(?=[；;。]|$)", "", body)
    body = re.sub(r"(?<=[：:；;])\s*[、，,]+", "", body)

    # 2. 移除因条目被删而变空的“**科室**：”或“科室：”子标签
    for _ in range(4):
        new_body = _EMPTY_SUBLABEL_RE.sub("", body)
        new_body = re.sub(r"[；;]\s*[；;]+", "；", new_body)
        new_body = re.sub(r"^\s*[；;、，,]+\s*", "", new_body)
        new_body = re.sub(r"\s*[；;、，,]+\s*$", "", new_body)
        if new_body == body:
            break
        body = new_body

    body = body.strip()
    meaningful = re.sub(r"[\s*•\-、，,；;：:。！？!?（）()\[\]【】]", "", body)
    if len(meaningful) < 2:
        return ""
    return f"{prefix}{body}"


def _drop_empty_headings(lines: List[str]) -> List[str]:
    """剔除内容被清空后悬空的 Markdown / 中文序号章节标题，避免留下光秃标题。"""
    result = list(lines)
    while True:
        changed = False
        new_lines: List[str] = []
        n = len(result)
        for idx, line in enumerate(result):
            if _SECTION_HEADING_RE.match(line):
                # 向后跳过空行，检查是否存在正文
                j = idx + 1
                while j < n and not result[j].strip():
                    j += 1
                if j >= n or _SECTION_HEADING_RE.match(result[j]):
                    changed = True
                    continue
            new_lines.append(line)
        result = new_lines
        if not changed:
            break
    return result


def _normalize_plain(text: str) -> str:
    """去除列表前缀、Markdown 加粗与多余空白，便于核验片段与带格式原文对齐匹配。"""
    s = _BULLET_PREFIX_RE.sub("", text or "")
    s = re.sub(r"\*\*", "", s)
    return re.sub(r"\s+", "", s).strip()


def _strip_snippets_from_answer(answer: str, snippets_to_strip: List[str]) -> str:
    """从草稿回答中精准净除所有缺乏本地依据的发散片段及通用提醒板块，并修复标点与悬空标题。"""
    cleaned_base = _strip_generic_reminder_section(answer or "")
    if not cleaned_base or not snippets_to_strip:
        return cleaned_base

    norm_snippets = [
        (sn.strip(), _normalize_plain(sn))
        for sn in snippets_to_strip
        if sn and sn.strip()
    ]
    lines = cleaned_base.replace("\r\n", "\n").split("\n")
    out_lines: List[str] = []
    for line in lines:
        if not line.strip():
            out_lines.append(line)
            continue
        plain_line = _normalize_plain(line)
        # 1. 若整行（去除加粗/列表符后）被某条非本地片段完全或主体覆盖，直接整行净除
        drop_whole_line = False
        if plain_line and not _SECTION_HEADING_RE.match(line):
            for _, norm_sn in norm_snippets:
                if len(norm_sn) < 6:
                    continue
                if plain_line == norm_sn or (len(plain_line) >= 6 and plain_line in norm_sn):
                    drop_whole_line = True
                    break
                if norm_sn in plain_line and (len(norm_sn) / max(1, len(plain_line))) >= 0.65:
                    drop_whole_line = True
                    break
        if drop_whole_line:
            continue

        # 2. 行内局部非本地条目（如疾病列表里的某一项）精准剔除并清理残留标点
        updated = line
        modified = False
        for raw_sn, _ in norm_snippets:
            plain_sn = re.sub(r"\*\*", "", raw_sn).strip()
            for variant in (
                raw_sn,
                raw_sn.rstrip("。；;，,、"),
                _INLINE_CITATION_RE.sub("", raw_sn).strip(),
                plain_sn,
                plain_sn.rstrip("。；;，,、"),
            ):
                if variant and variant in updated:
                    updated = updated.replace(variant, "")
                    modified = True
                    break
        if modified:
            cleaned = _cleanup_modified_line(updated)
            if cleaned:
                out_lines.append(cleaned)
        else:
            out_lines.append(line)

    out_lines = _drop_empty_headings(out_lines)
    merged = "\n".join(out_lines)
    merged = re.sub(r"\n{3,}", "\n\n", merged).strip()
    return merged


@dataclass
class GuardrailResult:
    final_answer: str
    status: str
    reliability: str  # verified | low_confidence | unverified | not_applicable
    notice: str
    unsupported_snippets: List[str] = field(default_factory=list)


class FactGuardrail:
    def __init__(self, llm_port: LLMPort, max_answer_chars: int = 2500):
        self.llm = llm_port
        self.max_answer_chars = max_answer_chars

    def verify(
        self,
        *,
        draft_answer: str,
        evidence_text: str,
        status: str,
        current_reliability: str,
        current_notice: str,
    ) -> GuardrailResult:
        if (  # 固定 KG 已验证/无需核验/已拒答/LLM 不可用时跳过核验，零额外开销
            current_reliability in {"verified", "not_applicable"}
            or status in {"insufficient_evidence", "rejected"}
            or not self.llm.is_available
        ):
            return GuardrailResult(
                final_answer=draft_answer,
                status=status,
                reliability=current_reliability,
                notice=current_notice or HEALTH_DISCLAIMER,
                unsupported_snippets=[],
            )

        # 先无条件剥离模型擅自追加的“通用安全提醒 / 通用提醒”板块
        base_answer = _strip_generic_reminder_section(draft_answer)

        try:
            check = self.llm.chat_json(  # 独立核验员：比对检索证据与草稿，识别并净除所有非本地发散内容
                [
                    {"role": "system", "content": "你是严谨的大健康事实核验员，只输出合法 JSON。"},
                    {
                        "role": "user",
                        "content": RELIABILITY_CHECK_PROMPT.format(
                            evidence=evidence_text, draft_answer=base_answer
                        ),
                    },
                ],
                fast=True,
                max_tokens=900,
            )
            verdict = str(check.get("verdict", "")).lower().strip()
            reason = str(check.get("reason") or "部分内容缺乏直接知识库依据").strip()
            raw_snippets = check.get("unsupported_snippets") or []
            cleaned_raw = [
                str(s).strip()
                for s in raw_snippets
                if s and len(str(s).strip()) >= 4
            ]
            # 过滤纯来源标签、过渡句与急症单句“拨打120/尽快就诊”提醒；其余全部作为待净除发散片段
            strip_list = [
                s
                for s in cleaned_raw
                if not _is_non_substantive_snippet(s) and not _is_brief_emergency_redirect(s)
            ][:15]

            if verdict == "supported" or (verdict == "partial" and cleaned_raw and not strip_list):
                return GuardrailResult(
                    final_answer=self._truncate(base_answer),
                    status=status,
                    reliability="verified",
                    notice=current_notice or HEALTH_DISCLAIMER,
                    unsupported_snippets=[],
                )

            if verdict == "unsupported":  # 级别 2：严重脱离证据/编造 -> 硬拦截不展示草稿
                logger.warning("事实护栏硬拦截 unsupported 草稿: %s", reason)
                blocked_answer = (
                    "经可靠性核验，本次生成内容的核心信息缺乏已有知识库或医学资料的直接支持，"
                    "为避免误导已自动拦截展示。请参考下方原始来源条目，或补充更明确的问题后重试。"
                )
                return GuardrailResult(
                    final_answer=blocked_answer,
                    status="insufficient_evidence",
                    reliability="low_confidence",
                    notice=f"高风险拦截：{reason}。{HEALTH_DISCLAIMER}",
                    unsupported_snippets=[],
                )

            if not strip_list:  # partial 但未返回具体可剔除片段 -> 明确提示依据不足（不标黄）
                return GuardrailResult(
                    final_answer=self._truncate(base_answer),
                    status=status,
                    reliability="low_confidence",
                    notice=f"依据核验提示：{reason}。{HEALTH_DISCLAIMER}",
                    unsupported_snippets=[],
                )

            # 严格净除所有非本地发散内容（疾病/药品/急救操作步骤/日常护理常识等），绝不展示也不标黄
            cleaned_answer = _strip_snippets_from_answer(base_answer, strip_list)

            # 若净除后剩余内容不足（说明主体均为非本地发散内容），直接回退为诚实的“依据不足”提示
            if len(re.sub(r"\s+", "", cleaned_answer)) < 8:
                logger.warning("净除非本地发散内容后无有效本地依据，返回依据不足: %s", reason)
                blocked_answer = (
                    "经可靠性核验，当前星邻大健康本地知识库暂未收录与该问题直接相关的依据，"
                    "暂无法展开作答。建议补充更明确的疾病或症状信息，或直接咨询专业医生。"
                )
                return GuardrailResult(
                    final_answer=blocked_answer,
                    status="insufficient_evidence",
                    reliability="low_confidence",
                    notice=f"依据不足提示：{reason}。{HEALTH_DISCLAIMER}",
                    unsupported_snippets=[],
                )

            logger.info("事实护栏已自动净除 %d 条非本地/发散片段: %s", len(strip_list), strip_list)
            return GuardrailResult(
                final_answer=self._truncate(cleaned_answer),
                status=status,
                reliability="verified",
                notice=current_notice or HEALTH_DISCLAIMER,
                unsupported_snippets=[],
            )
        except Exception as exc:  # 核验自身异常时不阻断主流程，但降为 unverified 绝不冒充已验证（12.5）
            logger.warning("回答可靠性核验失败（不阻断返回）: %s", type(exc).__name__)
            return GuardrailResult(
                final_answer=self._truncate(base_answer),
                status=status,
                reliability="unverified",
                notice=current_notice or HEALTH_DISCLAIMER,
                unsupported_snippets=[],
            )

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_answer_chars:
            return text
        return text[: self.max_answer_chars - 20].rstrip() + "……（内容已精简）"
