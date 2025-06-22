"""离线入库脚本：将 medical.json 疾病百科与医学文献（.pdf / .md / .txt）切片写入 Docker Milvus 2.6.1。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Set

from contexts.health_qa.infrastructure.milvus_adapter import MilvusVectorAdapter
from core.config import get_settings
from core.logging import logger

PRIORITY_DISEASES = {  # 高频核心病种优先入库，防止 --limit 截断遗漏
    "感冒", "流行性感冒", "高血压", "糖尿病", "肺炎", "细菌性肺炎", "支气管炎",
    "慢性支气管炎", "急性支气管炎", "哮喘", "胃炎", "慢性胃炎", "胃溃疡",
    "失眠", "失眠症", "偏头痛", "冠心病", "脂肪肝", "痛风", "过敏性鼻炎",
    "咽炎", "慢性咽炎", "急性咽炎", "腹泻", "便秘", "贫血", "颈椎病",
    "腰椎间盘突出", "湿疹", "荨麻疹", "成人呼吸窘迫综合征", "肺泡蛋白质沉积症",
}

_REFERENCES_HEADING_RE = re.compile(  # 匹配参考文献标题，自动丢弃文末引文噪声
    r"(?m)^\s*(?:参\s*考\s*文\s*献|References?|REFERENCES?)\s*[:：]?\s*$"
)
_HEADER_NOISE_RE = re.compile(
    r"^\s*(?:[·•\-—]?\s*\d{1,5}\s*[·•\-—]?|https?://\S+|E-?mail[:：].*|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}.*|"
    r"Vol\.\s*\d+.*|DOI[:：].*|收稿日期[:：].*|基金项目[:：].*)\s*$",
    re.IGNORECASE,
)
_MID_LINE_BREAK_RE = re.compile(  # 修复 PDF 抽取导致的中文句中硬换行
    r"(?<=[\u4e00-\u9fff，、；：（）《》“”\-\d])\n(?=[\u4e00-\u9fff（《“\da-zA-Z\[［])"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")  # 按中文句末标点分句，保留完整语义


def build_chunks_from_medical_json(path: Path, limit: int = 200) -> List[Dict[str, str]]:
    priority_rows: List[dict] = []
    other_rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            if name in PRIORITY_DISEASES:
                priority_rows.append(item)
            else:
                other_rows.append(item)

    selected = priority_rows + other_rows
    if limit > 0:
        selected = selected[:limit]

    chunks: List[Dict[str, str]] = []
    for item in selected:
        name = str(item.get("name", "")).strip()
        parts: List[str] = [f"疾病名称：{name}"]
        if item.get("desc"):
            parts.append(f"疾病简介：{str(item['desc']).strip()}")
        if item.get("symptom"):
            parts.append(f"常见症状：{'、'.join(item['symptom'][:15])}")
        if item.get("cause"):
            parts.append(f"常见病因：{str(item['cause']).strip()[:600]}")
        if item.get("prevent"):
            parts.append(f"预防与日常调理：{str(item['prevent']).strip()[:600]}")
        if item.get("cure_way"):
            cw = item["cure_way"]
            cw_str = "、".join(cw) if isinstance(cw, list) else str(cw)
            parts.append(f"常见治疗方式：{cw_str}")
        if item.get("do_eat"):
            parts.append(f"适宜食物：{'、'.join(item['do_eat'][:10])}")
        if item.get("not_eat"):
            parts.append(f"建议忌口：{'、'.join(item['not_eat'][:10])}")
        if item.get("check"):
            parts.append(f"常见检查：{'、'.join(item['check'][:10])}")

        chunks.append(
            {
                "doc_name": name,
                "source": "星邻大健康知识资料库(medical.json)",
                "location": f"疾病条目:{name}",
                "text": "\n".join(parts),
            }
        )
    return chunks


def _clean_doc_title(stem: str) -> str:
    title = re.sub(r"_NormalPdf(\s*\(\d+\))?$", "", stem, flags=re.IGNORECASE)
    title = re.sub(r"\s*\(\d+\)$", "", title)
    return title.strip() or stem


def _clean_pdf_page_text(raw_text: str) -> str:
    lines = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if _HEADER_NOISE_RE.match(stripped):
            continue
        lines.append(stripped)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = _MID_LINE_BREAK_RE.sub("", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _split_semantic_chunks(text: str, chunk_size: int = 600, overlap: int = 100) -> List[str]:  # 句子级滑窗切片（超长句回退定长滑窗 + 重叠防断句）
    if not text.strip():
        return []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    chunks: List[str] = []
    buf = ""
    for sent in sentences:
        if len(sent) > chunk_size:
            if buf:
                chunks.append(buf.strip())
                buf = ""
            start = 0
            while start < len(sent):
                chunks.append(sent[start : start + chunk_size].strip())
                start += max(1, chunk_size - overlap)
            continue
        if len(buf) + len(sent) <= chunk_size:
            buf = f"{buf}{sent}" if buf else sent
        else:
            if buf:
                chunks.append(buf.strip())
            tail = buf[-overlap:].strip() if overlap > 0 and len(buf) > overlap else ""  # 携带上段尾部重叠文本，保留跨段上下文
            buf = f"{tail}{sent}" if tail else sent

    if buf.strip():
        if chunks and len(buf.strip()) < 100 and len(chunks[-1]) + len(buf.strip()) <= chunk_size + 120:  # 过短尾段并入上一段，减少碎块
            chunks[-1] = f"{chunks[-1]}\n{buf.strip()}"
        else:
            chunks.append(buf.strip())
    return chunks


def build_chunks_from_pdf(pdf_path: Path, chunk_size: int = 600, overlap: int = 100) -> List[Dict[str, str]]:
    import pymupdf

    title = _clean_doc_title(pdf_path.stem)
    source = f"医学文献PDF:{pdf_path.name}"
    chunks: List[Dict[str, str]] = []
    doc = pymupdf.open(pdf_path)
    try:
        hit_references = False
        for page_idx, page in enumerate(doc, start=1):
            if hit_references:
                break
            raw = page.get_text("text") or ""
            if not raw.strip():
                continue
            ref_match = _REFERENCES_HEADING_RE.search(raw)
            if ref_match and page_idx >= max(2, len(doc) // 2):  # 仅在后半篇触发参考文献截断，防误切目录
                raw = raw[: ref_match.start()]
                hit_references = True
            cleaned = _clean_pdf_page_text(raw)
            if len(cleaned) < 40:
                continue
            pieces = _split_semantic_chunks(cleaned, chunk_size=chunk_size, overlap=overlap)
            for seg_idx, piece in enumerate(pieces, start=1):
                chunks.append(
                    {
                        "doc_name": title,
                        "source": source,
                        "location": f"第{page_idx}页-第{seg_idx}段",
                        "text": f"《{title}》\n{piece}",  # 切片前拼接标题，提升语义检索召回率
                    }
                )
    finally:
        doc.close()
    return chunks


def build_chunks_from_dir(extra_dir: Path, chunk_size: int = 600, overlap: int = 100) -> List[Dict[str, str]]:
    chunks: List[Dict[str, str]] = []
    if not extra_dir.exists():
        logger.warning("外部资料目录不存在: %s", extra_dir)
        return chunks
    all_files = [
        p for p in extra_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    ]
    all_files.sort(key=lambda p: (bool(re.search(r"\(\d+\)$", p.stem)), p.name))

    seen_hashes: Set[str] = set()
    file_count = 0
    skipped_dup = 0
    for file_path in all_files:
        file_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()  # 按内容哈希去重，跳过重复下载的文献副本
        if file_hash in seen_hashes:
            skipped_dup += 1
            logger.info("跳过重复文件（SHA256 一致）: %s", file_path.name)
            continue
        seen_hashes.add(file_hash)
        file_count += 1
        if file_path.suffix.lower() == ".pdf":
            pdf_chunks = build_chunks_from_pdf(file_path, chunk_size=chunk_size, overlap=overlap)
            logger.info("PDF 切片完成: %s -> %d 段", file_path.name, len(pdf_chunks))
            chunks.extend(pdf_chunks)
        else:
            content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            if not content:
                continue
            title = _clean_doc_title(file_path.stem)
            for idx, piece in enumerate(_split_semantic_chunks(content, chunk_size=chunk_size, overlap=overlap), start=1):
                chunks.append(
                    {
                        "doc_name": title,
                        "source": f"医学资料文件:{file_path.name}",
                        "location": f"第{idx}段",
                        "text": f"《{title}》\n{piece}",
                    }
                )
    logger.info("目录 %s 解析完成: %d 个唯一文件（跳过 %d 重复），共 %d 条切片", extra_dir, file_count, skipped_dup, len(chunks))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="将大健康资料写入 Milvus 向量库")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--extra-dir", type=str, default="")
    parser.add_argument("--pdf-only", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()

    settings = get_settings()
    store = MilvusVectorAdapter(settings=settings)
    docs: List[Dict[str, str]] = []
    if not args.pdf_only:
        docs.extend(build_chunks_from_medical_json(Path(settings.medical_data_path), limit=args.limit))
    if args.extra_dir:
        docs.extend(build_chunks_from_dir(Path(args.extra_dir), chunk_size=args.chunk_size, overlap=args.overlap))
    logger.info("准备导入 %d 条文档切片到 Milvus 集合 %s", len(docs), settings.milvus_collection)
    inserted = store.upsert_documents(docs)
    logger.info("Milvus 入库完成，本次新写入 %d 条切片", inserted)


if __name__ == "__main__":
    main()
