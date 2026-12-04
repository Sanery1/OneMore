"""Long-document file loader shared by bench/ and evaluation/."""
from __future__ import annotations

import json
import pathlib
from typing import Dict, List

_SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".json", ".pdf", ".docx"}


def _infer_topic_from_name(name: str) -> str:
    lower = name.lower()
    if any(k in lower for k in ("营养", "饮食", "nutrition", "diet", "补剂")):
        return "nutrition"
    if any(k in lower for k in ("通用", "作息", "睡眠", "general")):
        return "general"
    return "training"


def read_long_document_file(file_path: pathlib.Path) -> Dict[str, str]:
    """读取单篇长文档（支持 .md/.txt/.json，若环境安装了 pypdf/python-docx 也支持 .pdf/.docx）。"""
    suffix = file_path.suffix.lower()
    inferred_topic = _infer_topic_from_name(file_path.stem)
    if suffix in {".md", ".markdown", ".txt"}:
        content = file_path.read_text(encoding="utf-8", errors="replace")
        return {
            "document_id": file_path.stem,
            "title": file_path.stem,
            "topic": inferred_topic,
            "content": content,
            "source_path": str(file_path),
        }
    if suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "content" in raw:
            return {
                "document_id": str(raw.get("document_id") or file_path.stem),
                "title": str(raw.get("title") or file_path.stem),
                "topic": str(raw.get("topic") or "training"),
                "content": str(raw["content"]),
                "source_path": str(file_path),
            }
        raise ValueError(f"JSON 长文档格式需包含 content 字段: {file_path}")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as ex:
            raise RuntimeError(
                f"读取 PDF 需要 pypdf（pip install pypdf），或先将 {file_path.name} 转为 .md/.txt"
            ) from ex
        reader = PdfReader(str(file_path))
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        return {
            "document_id": file_path.stem,
            "title": file_path.stem,
            "topic": "training",
            "content": "\n\n".join(p for p in pages if p),
            "source_path": str(file_path),
        }
    if suffix == ".docx":
        try:
            import docx  # type: ignore
        except ImportError as ex:
            raise RuntimeError(
                f"读取 DOCX 需要 python-docx（pip install python-docx），或先将 {file_path.name} 转为 .md/.txt"
            ) from ex
        d = docx.Document(str(file_path))
        text = "\n".join(p.text.strip() for p in d.paragraphs if p.text.strip())
        return {
            "document_id": file_path.stem,
            "title": file_path.stem,
            "topic": "training",
            "content": text,
            "source_path": str(file_path),
        }
    raise ValueError(f"不支持的文件格式: {file_path.suffix}")


def load_long_documents_from_dir(input_dir: pathlib.Path | str) -> List[Dict[str, str]]:
    """扫描目录下所有受支持的长文档文件。"""
    root = pathlib.Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"长文档目录不存在: {root}")
    docs: List[Dict[str, str]] = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES:
            docs.append(read_long_document_file(path))
    return docs
