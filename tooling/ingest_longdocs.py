"""
线上知识库长文档一键自动切片与入库工具。

用途：
  将专业长文档（如 `data/eval/long_docs/` 下的《基础肌动学.md》《健身营养书.md》）
  按线上终版 RAG 配置（默认 `BAAI/bge-m3` 1024 维 + 无冗余 `parent_child` 父子分块）
  自动分配 `topic`（`training` / `nutrition` / `general`）并写入线上 `KnowledgeBase`。

用法：
  1. Docker Compose 线上环境（直连 `echomind-chromadb` 容器并持久化到 `chromadb-data` 卷）：
     docker compose exec echomind python -m tooling.ingest_longdocs

  2. 本机持久化模式（写入指定本地 Chroma 目录）：
     python -m tooling.ingest_longdocs --chroma-path ./data/chroma_online

  3. 仅预览文件与自动识别的 topic（不实际入库）：
     python -m tooling.ingest_longdocs --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from tooling.knowledge_base import KnowledgeBase

SUPPORTED_SUFFIXES = {".md", ".txt", ".json"}
VALID_TOPICS = {"general", "training", "nutrition"}


def infer_topic_for_filename(filename: str) -> str:
    """根据文件名自动推断线上专业 Agent 对应的知识主题。"""
    lower = (filename or "").lower()
    if any(k in lower for k in ("营养", "饮食", "补剂", "膳食", "蛋白", "nutrition", "diet", "supplement")):
        return "nutrition"
    if any(k in lower for k in ("肌动", "训练", "解剖", "力量", "有氧", "动作", "体能", "康复", "training", "kinesiology", "biomech")):
        return "training"
    return "general"


def load_long_docs_for_kb(
    input_dir: str | pathlib.Path,
    *,
    topic_override: Optional[str] = None,
) -> List[Dict[str, str]]:
    """从目录读取 `.md`/`.txt`/`.json` 长文档并自动打上 `topic` 与稳定 `document_id`。"""
    if topic_override is not None and topic_override not in VALID_TOPICS:
        raise ValueError(f"topic 必须是 {sorted(VALID_TOPICS)} 之一，当前: {topic_override!r}")

    root = pathlib.Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"长文档目录不存在: {root}")

    docs: List[Dict[str, str]] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        if path.suffix.lower() == ".json":
            raw = json.loads(text)
            items = raw.get("documents", raw) if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                continue
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title") or "").strip()
                content = str(item.get("content") or "").strip()
                if not title or not content:
                    continue
                topic = topic_override or str(item.get("topic") or "").strip() or infer_topic_for_filename(title)
                if topic not in VALID_TOPICS:
                    topic = "general"
                doc_id = str(item.get("document_id") or f"longdoc:{path.stem}:{idx}").strip()
                docs.append({
                    "document_id": doc_id,
                    "title": title,
                    "content": content,
                    "topic": topic,
                })
        else:
            title = path.stem.strip()
            topic = topic_override or infer_topic_for_filename(path.name)
            docs.append({
                "document_id": f"longdoc:{title}",
                "title": title,
                "content": text,
                "topic": topic,
            })
    return docs


def ingest_long_docs_to_kb(
    kb: KnowledgeBase,
    input_dir: str | pathlib.Path,
    *,
    topic_override: Optional[str] = None,
    include_default_cards: bool = True,
) -> Dict[str, Any]:
    """将指定目录长文档自动切片向量化并写入线上 `KnowledgeBase`。"""
    docs = load_long_docs_for_kb(input_dir, topic_override=topic_override)
    if not docs:
        return {
            "status": "empty",
            "docs_loaded": 0,
            "added_chunks": 0,
            "total_chunks": kb.doc_count,
            "embedding_status": kb.embedding_status(),
        }

    default_cards_added = 0
    if include_default_cards:
        default_path = pathlib.Path(__file__).resolve().parents[1] / "knowledge" / "fitness_knowledge.json"
        if default_path.exists():
            default_docs = json.loads(default_path.read_text(encoding="utf-8"))["documents"]
            default_cards_added = kb.add_documents(default_docs)

    added_chunks = kb.add_documents(docs)
    return {
        "status": "ok",
        "docs_loaded": len(docs),
        "documents": [
            {
                "document_id": d["document_id"],
                "title": d["title"],
                "topic": d["topic"],
                "chars": len(d["content"]),
            }
            for d in docs
        ],
        "default_cards_chunks": default_cards_added,
        "longdoc_chunks": added_chunks,
        "total_chunks": kb.doc_count,
        "embedding_status": kb.embedding_status(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tooling.ingest_longdocs",
        description="将专业长文档按线上终版 RAG 配置自动切片并导入 KnowledgeBase",
    )
    parser.add_argument("--input-dir", default="data/eval/long_docs", help="长文档目录（默认 data/eval/long_docs）")
    parser.add_argument(
        "--topic",
        default=None,
        choices=["general", "training", "nutrition"],
        help="强制指定所有文件的 topic（默认按文件名自动识别）",
    )
    parser.add_argument("--chroma-host", default="", help="覆盖 CHROMA_HOST（留空读环境变量）")
    parser.add_argument("--chroma-port", type=int, default=0, help="覆盖 CHROMA_PORT（留空读环境变量）")
    parser.add_argument("--chroma-path", default="", help="覆盖本地持久化目录 CHROMA_PERSIST_DIRECTORY")
    parser.add_argument("--chunking", default=None, help="覆盖分片策略（默认读 RAG_CHUNKING_STRATEGY=parent_child）")
    parser.add_argument("--no-default-cards", action="store_true", help="不同步写入默认 27 条精审短卡片")
    parser.add_argument("--dry-run", action="store_true", help="仅预览将要导入的文档和 topic，不执行入库")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    docs = load_long_docs_for_kb(args.input_dir, topic_override=args.topic)
    if args.dry_run:
        preview = [
            {"document_id": d["document_id"], "title": d["title"], "topic": d["topic"], "chars": len(d["content"])}
            for d in docs
        ]
        print(json.dumps({"dry_run": True, "count": len(preview), "documents": preview}, ensure_ascii=False, indent=2))
        return 0

    if not docs:
        print(f"未在 {args.input_dir} 找到可导入的 .md/.txt/.json 文档。", file=sys.stderr)
        return 1

    kb = KnowledgeBase(
        chroma_host=args.chroma_host or os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=args.chroma_port or int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=args.chroma_path or os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma"),
        chunking_strategy=args.chunking,
    )
    summary = ingest_long_docs_to_kb(
        kb,
        args.input_dir,
        topic_override=args.topic,
        include_default_cards=not args.no_default_cards,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
